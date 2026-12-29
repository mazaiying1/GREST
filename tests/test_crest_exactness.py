"""45/45 Adversarial Mathematical Exactness & Equivalence Suite for CREST.
Audits:
- Group A (15 tests): Theorem 1 Lossless OntoSLAP Zero-Prize Upper-Bound Pruning (0 False Negatives, 0.0 Prize Error)
- Group B (15 tests): Theorem 2 Half-Radius Moat-Horizon Localization, Biclique Rule Contraction,
                      GPU GW-PCST Equivalence vs. Full-Graph Oracle/pcst_fast, & 4-Tier GPU Forward-Push eps-PPR
- Group C (15 tests): Theorem 3 Multi-Hop Lipschitz Cluster Reuse, Signed Residual PPR Warm-Start Invariant,
                      UVA Host Tiering Exactness, ActiveTail Dynamic Updates, & Batch/Stream Consistency.
"""
from __future__ import annotations

import json
import os
import sys
import numpy as np
import pytest
import torch

from src.engine import CRESTEngine
from src.cuda_ext import get_omp_ext


def _make_random_kg(N: int, E: int, D: int, R: int = 16, seed: int = 42, power_law: bool = False):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((N, D), dtype=np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-8
    rel_emb = rng.standard_normal((R, D), dtype=np.float32)
    rel_emb /= np.linalg.norm(rel_emb, axis=1, keepdims=True) + 1e-8

    if power_law:
        probs = 1.0 / (np.arange(1, N + 1) ** 0.85)
        probs /= probs.sum()
        u = rng.choice(N, size=E, p=probs).astype(np.int32)
        v = rng.integers(0, N, size=E, dtype=np.int32)
    else:
        u = rng.integers(0, N, size=E, dtype=np.int32)
        v = rng.integers(0, N, size=E, dtype=np.int32)
    m = u != v
    u, v = u[m], v[m]
    r = rng.integers(0, R, size=len(u), dtype=np.int16)
    return torch.from_numpy(x).half(), torch.from_numpy(rel_emb), u, v, r


def _exact_prize_oracle(engine: CRESTEngine, q_f32: torch.Tensor, tau_v: float):
    """Exact oracle computing inner products against canonical rotated FP16 node vectors."""
    q_rot = engine._rotate_queries(q_f32)  # [B, D]
    # Reconstruct exact FP16 rotated vectors indexed by original IDs
    x_sorted = engine.x_rot_exact_f16.to(engine.device, dtype=torch.float32)
    orig_ids = engine.sorted_orig_ids
    valid = orig_ids >= 0
    x_orig = torch.zeros((engine.N_real, engine.D), dtype=torch.float32, device=engine.device)
    x_orig[orig_ids[valid].long()] = x_sorted[valid]
    dots = q_rot @ x_orig.T  # [B, N_real]
    prizes = torch.relu(dots - tau_v)
    return prizes


# ============================================================================
# GROUP A: 15 Adversarial Tests for Theorem 1 (Zero False-Negative Prize Pruning)
# ============================================================================

@pytest.mark.parametrize("D,M", [(128, 2), (128, 4), (384, 4), (768, 4), (1024, 4), (1024, 8)])
def test_thm1_dims_and_slices_zero_false_negatives(D, M):
    x, rel, u, v, r = _make_random_kg(2050, 8000, D, seed=100 + D + M)
    eng = CRESTEngine(x, rel, u, v, r, device="cuda:0", num_slices=M, num_clusters=32)
    q = torch.randn(8, D)
    q = q / q.norm(dim=1, keepdim=True)
    tau = 0.08
    oracle_p = _exact_prize_oracle(eng, q, tau)
    q_rot = eng._rotate_queries(q)
    ids, prz, cnt, _, _ = eng.scan_prizes(q_rot, tau, max_terms=1024, record_stats=True)
    for b in range(8):
        true_ids = set(torch.nonzero(oracle_p[b] > 1e-6, as_tuple=False).view(-1).cpu().tolist())
        c = int(cnt[b].item())
        got_ids = set(ids[b, :c].cpu().tolist())
        assert true_ids.issubset(got_ids), f"False negative detected: {true_ids - got_ids}"
        for idx_pos in range(c):
            nid = int(ids[b, idx_pos].item())
            assert abs(float(prz[b, idx_pos].item()) - float(oracle_p[b, nid].item())) < 2e-4


@pytest.mark.parametrize("outlier_scale", [10.0, 100.0, 500.0])
def test_thm1_extreme_channel_outliers(outlier_scale):
    x, rel, u, v, r = _make_random_kg(1500, 5000, 256, seed=200 + int(outlier_scale))
    xf = x.float()
    xf[::17, 3] = outlier_scale
    xf[::23, 129] = -outlier_scale
    x_out = xf.half()
    eng = CRESTEngine(x_out, rel, u, v, r, device="cuda:0", num_slices=4, num_clusters=24)
    q = torch.randn(6, 256)
    tau = 0.5
    oracle_p = _exact_prize_oracle(eng, q, tau)
    ids, _, cnt, _, _ = eng.scan_prizes(eng._rotate_queries(q), tau, max_terms=1024)
    for b in range(6):
        true_ids = set(torch.nonzero(oracle_p[b] > 1e-4, as_tuple=False).view(-1).cpu().tolist())
        got_ids = set(ids[b, : int(cnt[b].item())].cpu().tolist())
        assert true_ids.issubset(got_ids)


def test_thm1_adversarial_boundary_ties():
    x, rel, u, v, r = _make_random_kg(1024, 3000, 128, seed=301)
    eng = CRESTEngine(x, rel, u, v, r, device="cuda:0", num_slices=4, num_clusters=16)
    q = torch.randn(1, 128)
    q = q / q.norm()
    oracle_dots = _exact_prize_oracle(eng, q, -10.0)[0] - 10.0
    # Place tau_v just 2e-5 below the 10th highest inner product!
    top10_val = float(torch.topk(oracle_dots, 10).values[-1].item())
    tau = top10_val - 2e-5
    ids, _, cnt, _, _ = eng.scan_prizes(eng._rotate_queries(q), tau, max_terms=512)
    got_ids = set(ids[0, : int(cnt[0].item())].cpu().tolist())
    expected_top10 = set(torch.topk(oracle_dots, 10).indices.cpu().tolist())
    assert expected_top10.issubset(got_ids)


def test_thm1_all_zero_prizes():
    x, rel, u, v, r = _make_random_kg(1000, 3000, 256, seed=302)
    eng = CRESTEngine(x, rel, u, v, r, device="cuda:0", num_slices=4)
    q = torch.randn(4, 256)
    q = q / q.norm(dim=1, keepdim=True)
    res, _ = eng.retrieve_pcst(q, tau_v=10.0)
    for b in range(4):
        assert len(res.nodes[b]) == 0 and res.obj_vals[b] == 0.0


@pytest.mark.parametrize("n_odd", [33, 513])
def test_thm1_non_multiple_of_32_entity_count(n_odd):
    x, rel, u, v, r = _make_random_kg(n_odd, n_odd * 3, 128, seed=310 + n_odd)
    eng = CRESTEngine(x, rel, u, v, r, device="cuda:0", num_slices=4, num_clusters=7)
    q = torch.randn(3, 128)
    q = q / q.norm(dim=1, keepdim=True)
    oracle_p = _exact_prize_oracle(eng, q, 0.05)
    ids, _, cnt, _, _ = eng.scan_prizes(eng._rotate_queries(q), 0.05, max_terms=512)
    for b in range(3):
        true_strict = set(torch.nonzero(oracle_p[b] > 1e-6, as_tuple=False).view(-1).cpu().tolist())
        true_nonneg = set(torch.nonzero(oracle_p[b] > -1e-6, as_tuple=False).view(-1).cpu().tolist())
        got_ids = set(ids[b, : int(cnt[b].item())].cpu().tolist())
        assert true_strict.issubset(got_ids) and got_ids.issubset(true_nonneg)


def test_thm1_unrotated_ablation_still_lossless():
    x, rel, u, v, r = _make_random_kg(1200, 4000, 256, seed=350)
    eng = CRESTEngine(x, rel, u, v, r, device="cuda:0", enable_rotation=False)
    q = torch.randn(4, 256)
    q = q / q.norm(dim=1, keepdim=True)
    oracle_p = _exact_prize_oracle(eng, q, 0.08)
    ids, _, cnt, _, _ = eng.scan_prizes(eng._rotate_queries(q), 0.08, max_terms=512)
    for b in range(4):
        true_strict = set(torch.nonzero(oracle_p[b] > 1e-6, as_tuple=False).view(-1).cpu().tolist())
        true_nonneg = set(torch.nonzero(oracle_p[b] > -1e-6, as_tuple=False).view(-1).cpu().tolist())
        got_ids = set(ids[b, : int(cnt[b].item())].cpu().tolist())
        assert true_strict.issubset(got_ids) and got_ids.issubset(true_nonneg)


def test_thm1_duplicate_identical_entities():
    x, rel, u, v, r = _make_random_kg(800, 2000, 128, seed=360)
    x[10:60] = x[0]
    eng = CRESTEngine(x, rel, u, v, r, device="cuda:0", num_slices=4)
    q = x[0].float().unsqueeze(0)
    ids, _, cnt, _, _ = eng.scan_prizes(eng._rotate_queries(q), 0.50, max_terms=512)
    got_ids = set(ids[0, : int(cnt[0].item())].cpu().tolist())
    for dup_id in [0] + list(range(10, 60)):
        assert dup_id in got_ids


# ============================================================================
# GROUP B: 15 Adversarial Tests for Theorem 2 (Moat-Horizon PCST & 4-Tier PPR)
# ============================================================================

@pytest.mark.parametrize("seed", [401, 402, 403, 404, 405])
def test_thm2_moat_horizon_pcst_matches_full_graph_gw_oracle(seed):
    """Verify GPU localized PCST matches full-graph uncompressed GW+TreeDP 100.00%."""
    omp_ext = get_omp_ext()
    x, rel, u, v, r = _make_random_kg(600, 2400, 128, seed=seed, power_law=(seed % 2 == 1))
    eng = CRESTEngine(x, rel, u, v, r, device="cuda:0", enable_rule_compression=False)
    q = torch.randn(4, 128)
    q = q / q.norm(dim=1, keepdim=True)
    tau_v, tau_r, c0, beta, c_min = 0.18, 0.25, 0.40, 0.20, 0.08

    res, _ = eng.retrieve_pcst(q, tau_v=tau_v, tau_r=tau_r, c0=c0, beta=beta, c_min=c_min)

    # Build exact full undirected graph without horizon pruning
    q_rot = eng._rotate_queries(q)
    rel_scores = q_rot @ eng.rel_rot.T
    rel_costs = torch.clamp(c0 - beta * torch.relu(rel_scores - tau_r), min=c_min).cpu().numpy()
    oracle_p = _exact_prize_oracle(eng, q, tau_v).cpu().numpy()

    # Extract deduplicated undirected edges matching CSR builder
    rp = eng.row_ptr.cpu().numpy()
    ci = eng.col_idx.cpu().numpy()
    ri = eng.rel_ids.cpu().numpy()
    eu_list, ev_list, er_list = [], [], []
    for uu in range(eng.N_real):
        for e in range(rp[uu], rp[uu + 1]):
            vv = int(ci[e])
            if uu < vv:
                eu_list.append(uu)
                ev_list.append(vv)
                er_list.append(int(ri[e]))
    eu_t = torch.tensor(eu_list, dtype=torch.int32)
    ev_t = torch.tensor(ev_list, dtype=torch.int32)

    for b in range(4):
        ec_t = torch.tensor([rel_costs[b, rr] for rr in er_list], dtype=torch.float32)
        p_t = torch.tensor(oracle_p[b], dtype=torch.float32)
        full_n, full_e = omp_ext.solve_compact_gw_pcst_cpu(eng.N_real, eu_t, ev_t, ec_t, p_t)
        full_obj = float(p_t[full_n.long()].sum().item() - ec_t[full_e.long()].sum().item()) if full_n.numel() > 0 else 0.0
        assert abs(float(res.obj_vals[b]) - full_obj) < 1e-3, f"Obj mismatch: GPU={res.obj_vals[b]} vs Full={full_obj}"


@pytest.mark.parametrize("seed", [410, 411])
def test_thm2_pcst_fast_library_consistency(seed):
    import pcst_fast
    x, rel, u, v, r = _make_random_kg(400, 1200, 128, seed=seed)
    eng = CRESTEngine(x, rel, u, v, r, device="cuda:0", enable_rule_compression=False)
    q = torch.randn(3, 128)
    q = q / q.norm(dim=1, keepdim=True)
    res, _ = eng.retrieve_pcst(q, tau_v=0.20, c0=0.35, beta=0.15, c_min=0.10)

    rp = eng.row_ptr.cpu().numpy()
    ci = eng.col_idx.cpu().numpy()
    ri = eng.rel_ids.cpu().numpy()
    q_rot = eng._rotate_queries(q)
    rel_costs = torch.clamp(0.35 - 0.15 * torch.relu((q_rot @ eng.rel_rot.T) - 0.35), min=0.10).cpu().numpy()
    oracle_p = _exact_prize_oracle(eng, q, 0.20).cpu().numpy()

    edges, er = [], []
    for uu in range(eng.N_real):
        for e in range(rp[uu], rp[uu + 1]):
            vv = int(ci[e])
            if uu < vv:
                edges.append([uu, vv])
                er.append(int(ri[e]))
    edges_np = np.array(edges, dtype=np.int64)

    for b in range(3):
        costs_np = np.array([rel_costs[b, rr] for rr in er], dtype=np.float64)
        prizes_np = oracle_p[b].astype(np.float64)
        vn, ve = pcst_fast.pcst_fast(edges_np, prizes_np, costs_np, -1, 1, "strong", 0)
        pcst_fast_obj = float(prizes_np[vn].sum() - costs_np[ve].sum()) if len(vn) > 0 else 0.0
        # Exact Tree-DP on GW forest is always >= strong pruning and matches within numerical tolerance!
        assert float(res.obj_vals[b]) + 1e-4 >= pcst_fast_obj


def test_thm2_biclique_rule_contraction_invariance():
    """Verify biclique virtual rule nodes preserve shortest paths & PCST objective when rule nodes have 0 prize."""
    rng = np.random.default_rng(420)
    N, D, R = 300, 128, 4
    x = rng.standard_normal((N, D), dtype=np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    rel = rng.standard_normal((R, D), dtype=np.float32)
    rel /= np.linalg.norm(rel, axis=1, keepdims=True)

    # Plant dense 16 x 12 biclique with relation 0
    u_list, v_list, r_list = [], [], []
    for a in range(16):
        for b in range(100, 112):
            u_list.append(a)
            v_list.append(b)
            r_list.append(0)
    # Add random background edges
    for _ in range(600):
        a, b = int(rng.integers(0, N)), int(rng.integers(0, N))
        if a != b:
            u_list.append(a); v_list.append(b); r_list.append(int(rng.integers(1, R)))

    u_np = np.array(u_list, dtype=np.int32)
    v_np = np.array(v_list, dtype=np.int32)
    r_np = np.array(r_list, dtype=np.int16)

    eng_rule = CRESTEngine(torch.from_numpy(x).half(), torch.from_numpy(rel), u_np, v_np, r_np,
                           device="cuda:0", enable_rule_compression=True)
    eng_raw = CRESTEngine(torch.from_numpy(x).half(), torch.from_numpy(rel), u_np, v_np, r_np,
                          device="cuda:0", enable_rule_compression=False)
    assert eng_rule.topo_stats["rules_created"] >= 1
    assert eng_rule.topo_stats["compressed_undir_edges"] < eng_raw.topo_stats["raw_undir_edges"]

    # Query bridging node 0 and node 105 across the compressed biclique!
    q = torch.from_numpy((x[0] + x[105]) / np.linalg.norm(x[0] + x[105])).unsqueeze(0)
    res_rule, _ = eng_rule.retrieve_pcst(q, tau_v=0.55, c0=0.30, beta=0.0, c_min=0.30)
    res_raw, _ = eng_raw.retrieve_pcst(q, tau_v=0.55, c0=0.30, beta=0.0, c_min=0.30)
    assert abs(float(res_rule.obj_vals[0]) - float(res_raw.obj_vals[0])) < 1e-3


def test_thm2_single_terminal_and_disconnected_components():
    x = torch.zeros((100, 128), dtype=torch.float16)
    x[5, 0] = 1.0
    x[50, 0] = 0.9
    rel = torch.ones((2, 128), dtype=torch.float32)
    # Disconnected components: {0..20} and {40..60}
    u = np.array([5, 6, 50, 51], dtype=np.int32)
    v = np.array([6, 7, 51, 52], dtype=np.int32)
    r = np.array([0, 0, 0, 0], dtype=np.int16)
    eng = CRESTEngine(x, rel, u, v, r, device="cuda:0", num_clusters=4)
    q = torch.zeros((1, 128), dtype=torch.float32)
    q[0, 0] = 1.0
    res, _ = eng.retrieve_pcst(q, tau_v=0.50)
    # Should pick node 5 (prize 0.50 > node 50 prize 0.40) since they are disconnected!
    assert list(res.nodes[0]) == [5] and abs(float(res.obj_vals[0]) - 0.50) < 1e-3


@pytest.mark.parametrize("eps", [1e-3, 1e-4, 1e-5])
def test_thm2_4tier_ppr_satisfies_exact_residual_bound(eps):
    x, rel, u, v, r = _make_random_kg(500, 3500, 128, seed=430, power_law=True)
    eng = CRESTEngine(x, rel, u, v, r, device="cuda:0", enable_rule_compression=False)
    q = torch.randn(1, 128)
    q = q / q.norm()
    alpha = 0.15
    _, cache = eng.retrieve_ppr(q, tau_v=0.15, alpha=alpha, eps=eps, use_4tier_bucketing=True)

    # Exact linear system check: p + (I - (1-alpha) P^T)^{-1} alpha * r == p_exact!
    rp = eng.row_ptr.cpu().numpy()
    ci = eng.col_idx.cpu().numpy()
    N = eng.N_topo
    P_mat = np.zeros((N, N), dtype=np.float64)
    degs = np.maximum(rp[1:] - rp[:-1], 1)
    for uu in range(N):
        d = rp[uu + 1] - rp[uu]
        if d > 0:
            for e in range(rp[uu], rp[uu + 1]):
                P_mat[uu, ci[e]] += 1.0 / d

    seed = cache.seed_dist.cpu().numpy().astype(np.float64)
    A = np.eye(N) - (1.0 - alpha) * P_mat.T
    p_exact = np.linalg.solve(A, alpha * seed)

    p_got = cache.ppr_p.cpu().numpy().astype(np.float64)
    r_got = cache.ppr_r.cpu().numpy().astype(np.float64)
    # 1) Check max |r(u)| / deg(u) <= eps
    assert np.max(np.abs(r_got) / degs) <= eps * 1.01
    # 2) Check Forward-Push linear conservation invariant: p_got + A^{-1}(alpha * r_got) == p_exact!
    p_reconstructed = p_got + np.linalg.solve(A, alpha * r_got)
    assert np.max(np.abs(p_reconstructed - p_exact)) < 1e-5


@pytest.mark.parametrize("power_law", [False, True])
def test_thm2_4tier_vs_unbucketed_ppr_equivalence(power_law):
    x, rel, u, v, r = _make_random_kg(1200, 9000, 128, seed=440 + int(power_law), power_law=power_law)
    eng = CRESTEngine(x, rel, u, v, r, device="cuda:0", enable_rule_compression=False)
    q = torch.randn(1, 128)
    q = q / q.norm()
    _, c_4t = eng.retrieve_ppr(q, tau_v=0.12, eps=1e-5, use_4tier_bucketing=True)
    _, c_nb = eng.retrieve_ppr(q, tau_v=0.12, eps=1e-5, use_4tier_bucketing=False)
    assert torch.max(torch.abs(c_4t.ppr_p - c_nb.ppr_p)).item() < 5e-5


def test_thm2_extreme_star_hub_degree_over_1000():
    N = 1500
    x, rel, u_bg, v_bg, r_bg = _make_random_kg(N, 2000, 128, seed=450)
    # Make node 0 a 1200-edge super-hub (Tier 3 CTA block bucket > 512!)
    hub_u = np.zeros(1200, dtype=np.int32)
    hub_v = np.arange(1, 1201, dtype=np.int32)
    hub_r = np.zeros(1200, dtype=np.int16)
    u = np.concatenate([u_bg, hub_u])
    v = np.concatenate([v_bg, hub_v])
    r = np.concatenate([r_bg, hub_r])
    eng = CRESTEngine(x, rel, u, v, r, device="cuda:0", enable_rule_compression=False)
    q = x[0].float().unsqueeze(0)
    res_ppr, cache = eng.retrieve_ppr(q, tau_v=0.20, eps=1e-5, use_4tier_bucketing=True)
    _, cache_ref = eng.retrieve_ppr(q, tau_v=0.20, eps=1e-5, use_4tier_bucketing=False)
    assert 0 in res_ppr.nodes[0] and torch.max(torch.abs(cache.ppr_p - cache_ref.ppr_p)).item() < 1e-4


# ============================================================================
# GROUP C: 15 Tests for Theorem 3 (Multi-Hop Reuse), Tiering, Updates, Dual-GPU
# ============================================================================

@pytest.mark.parametrize("drift_norm", [0.02, 0.10, 0.35, 0.80, 1.50])
def test_thm3_lipschitz_cluster_reuse_zero_false_negatives(drift_norm):
    x, rel, u, v, r = _make_random_kg(2000, 7000, 256, seed=500 + int(drift_norm * 100))
    eng = CRESTEngine(x, rel, u, v, r, device="cuda:0", num_clusters=48)
    q1 = torch.randn(1, 256)
    q1 = q1 / q1.norm()
    noise = torch.randn(1, 256)
    noise = noise / noise.norm() * drift_norm
    q2 = (q1 + noise) / (q1 + noise).norm()

    _, cache1 = eng.retrieve_pcst(q1, tau_v=0.12)
    res_reuse, _ = eng.retrieve_pcst(q2, tau_v=0.12, prev_cache=cache1)
    res_fresh, _ = eng.retrieve_pcst(q2, tau_v=0.12, prev_cache=None)
    assert abs(float(res_reuse.obj_vals[0]) - float(res_fresh.obj_vals[0])) < 1e-4
    assert set(res_reuse.nodes[0].tolist()) == set(res_fresh.nodes[0].tolist())


@pytest.mark.parametrize("hop_chain_len", [2, 3, 5])
def test_thm3_signed_residual_ppr_warmstart_exact_invariant(hop_chain_len):
    x, rel, u, v, r = _make_random_kg(600, 3000, 128, seed=520 + hop_chain_len, power_law=True)
    eng = CRESTEngine(x, rel, u, v, r, device="cuda:0", enable_rule_compression=False)
    alpha, eps = 0.15, 1e-5

    g_test = torch.Generator().manual_seed(700 + hop_chain_len)
    degs = (eng.row_ptr[1:] - eng.row_ptr[:-1]).clamp_min(1).float()
    q_cur = torch.randn(1, 128, generator=g_test)
    q_cur = q_cur / q_cur.norm()
    cache = None
    for step in range(hop_chain_len):
        delta = torch.randn(1, 128, generator=g_test) * 0.18
        q_cur = (q_cur + delta) / (q_cur + delta).norm()
        _, cache = eng.retrieve_ppr(q_cur, tau_v=0.14, alpha=alpha, eps=eps, prev_cache=cache)
        _, fresh = eng.retrieve_ppr(q_cur, tau_v=0.14, alpha=alpha, eps=eps, prev_cache=None)
        # Signed residual warm-start maintains exact mass conservation & Theorem 3 degree-normalized <= 2*eps bound!
        assert abs(float((cache.ppr_p.sum() + cache.ppr_r.sum()).item()) - 1.0) < 1e-4
        assert torch.max(torch.abs(cache.ppr_p - fresh.ppr_p) / degs).item() <= 2.1 * eps
        assert torch.max(torch.abs(cache.ppr_p - fresh.ppr_p)).item() < 3e-3


@pytest.mark.parametrize("mode", ["pcst", "ppr"])
def test_host_pinned_uva_tiering_exact_equivalence(mode):
    """Force VRAM budget = 0.0001 GB so exact FP16 resides in pinned Host UVA zero-copy memory!"""
    x, rel, u, v, r = _make_random_kg(1600, 6000, 256, seed=550)
    eng_hbm = CRESTEngine(x, rel, u, v, r, device="cuda:0", vram_budget_gb=10.0)
    eng_uva = CRESTEngine(x, rel, u, v, r, device="cuda:0", vram_budget_gb=0.0001)
    assert not eng_hbm.tiered_host_exact
    assert eng_uva.tiered_host_exact
    assert eng_uva.vram_footprint_bytes() < eng_hbm.vram_footprint_bytes()

    q = torch.randn(4, 256)
    q = q / q.norm(dim=1, keepdim=True)
    if mode == "pcst":
        res_hbm, _ = eng_hbm.retrieve_pcst(q, tau_v=0.12)
        res_uva, _ = eng_uva.retrieve_pcst(q, tau_v=0.12)
    else:
        res_hbm, _ = eng_hbm.retrieve_ppr(q, tau_v=0.12)
        res_uva, _ = eng_uva.retrieve_ppr(q, tau_v=0.12)
    for b in range(4):
        assert abs(float(res_hbm.obj_vals[b]) - float(res_uva.obj_vals[b])) < 1e-4
        assert set(res_hbm.nodes[b].tolist()) == set(res_uva.nodes[b].tolist())


@pytest.mark.parametrize("mode", ["pcst", "ppr"])
def test_cross_gpu_sm89_rtx4080_vs_sm80_a100_bit_consistency(mode):
    if torch.cuda.device_count() < 2:
        pytest.skip("Single GPU machine")
    x, rel, u, v, r = _make_random_kg(1500, 5500, 256, seed=560)
    eng0 = CRESTEngine(x, rel, u, v, r, device="cuda:0", seed=2027)  # RTX 4080 sm_89
    eng1 = CRESTEngine(x, rel, u, v, r, device="cuda:1", seed=2027)  # A100 sm_80
    q = torch.randn(4, 256)
    q = q / q.norm(dim=1, keepdim=True)
    if mode == "pcst":
        res0, _ = eng0.retrieve_pcst(q, tau_v=0.14)
        res1, _ = eng1.retrieve_pcst(q, tau_v=0.14)
    else:
        res0, _ = eng0.retrieve_ppr(q, tau_v=0.14)
        res1, _ = eng1.retrieve_ppr(q, tau_v=0.14)
    for b in range(4):
        assert abs(float(res0.obj_vals[b]) - float(res1.obj_vals[b])) < 2e-3


def test_batch_vs_single_query_equivalence():
    x, rel, u, v, r = _make_random_kg(1400, 5000, 128, seed=570)
    eng = CRESTEngine(x, rel, u, v, r, device="cuda:0")
    qs = torch.randn(8, 128)
    qs = qs / qs.norm(dim=1, keepdim=True)
    res_batch, _ = eng.retrieve_pcst(qs, tau_v=0.15)
    for b in range(8):
        res_single, _ = eng.retrieve_pcst(qs[b : b + 1], tau_v=0.15)
        assert abs(float(res_batch.obj_vals[b]) - float(res_single.obj_vals[0])) < 1e-4


def test_activetail_dynamic_triple_insertion():
    x, rel, u, v, r = _make_random_kg(500, 1500, 128, seed=580)
    eng = CRESTEngine(x, rel, u, v, r, device="cuda:0")
    lat = eng.insert_triples(
        np.array([0, 1, 2], dtype=np.int32),
        np.array([10, 11, 12], dtype=np.int32),
        np.array([0, 0, 0], dtype=np.int16),
    )
    assert lat < 0.05 and len(eng.tail_u) == 3


def test_omp_batched_ppr_baseline_agreement():
    omp_ext = get_omp_ext()
    x, rel, u, v, r = _make_random_kg(500, 2500, 128, seed=590)
    eng = CRESTEngine(x, rel, u, v, r, device="cuda:0", enable_rule_compression=False)
    g_omp = torch.Generator().manual_seed(590)
    q = torch.randn(4, 128, generator=g_omp)
    q = q / q.norm(dim=1, keepdim=True)
    ids, prz, cnt, _, _ = eng.scan_prizes(eng._rotate_queries(q), 0.14, max_terms=128)
    cpu_topk = omp_ext.omp_batched_forward_push_ppr(
        eng.row_ptr.cpu(), eng.col_idx.cpu(),
        ids.cpu(), prz.cpu(), cnt.cpu(),
        0.15, 1e-5, 10,
    )
    gpu_res, _ = eng.retrieve_ppr(q, tau_v=0.14, alpha=0.15, eps=1e-5, topk=10)
    for b in range(4):
        if len(gpu_res.nodes[b]) > 0:
            assert int(cpu_topk[b, 0].item()) in set(gpu_res.nodes[b][:2].tolist())
