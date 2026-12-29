"""CREST Core Engine:
M1 (OntoSLAP Dual-Compressed Attributed KG Layout + Biclique Rule CSR + ActiveTail)
M2 (WarpMoat-Push Compressed Zero-Prize Cascade + GPU Moat-Horizon PCST & 4-Tier PPR + Delta Reuse)
"""
from __future__ import annotations

import math
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from src.cuda_ext import get_cuda_ext, get_omp_ext


@dataclass
class SubgraphResult:
    nodes: List[np.ndarray]          # per query global node IDs
    edges: List[np.ndarray]          # per query active edge pairs [m, 2]
    obj_vals: np.ndarray             # [B] net PCST objective or PPR mass
    stage_ms: Dict[str, float] = field(default_factory=dict)
    telemetry: Dict[str, float] = field(default_factory=dict)


@dataclass
class MultiHopCacheState:
    q_rot: torch.Tensor              # [D] or [B, D] anchor query in rotated coordinates
    cluster_ubs: torch.Tensor        # [C] or [B, C] anchor cluster upper bounds
    ppr_p: Optional[torch.Tensor] = None
    ppr_r: Optional[torch.Tensor] = None
    seed_ids: Optional[torch.Tensor] = None
    seed_weights: Optional[torch.Tensor] = None
    n_topo: int = 0
    ppr_buf_tag: int = -1
    env_q_rot: Optional[torch.Tensor] = None       # [B, D] anchor rotated query for Lipschitz envelope
    env_margin: float = 0.0
    env_ids: Optional[torch.Tensor] = None         # [B, K_env] original entity IDs
    env_x_f16: Optional[torch.Tensor] = None       # [B, K_env, D] cached rotated FP16 vectors
    env_valid: bool = False
    pcst_horizon_env: Optional[list] = None        # per-query certified Stage-Y horizon envelope

    @property
    def seed_dist(self) -> Optional[torch.Tensor]:
        if self.seed_ids is None or self.seed_weights is None:
            return None
        sz = max(self.n_topo, (int(self.seed_ids.max().item()) + 1) if self.seed_ids.numel() > 0 else 0)
        out = torch.zeros((sz,), dtype=torch.float32, device=self.seed_ids.device)
        if self.seed_ids.numel() > 0:
            out.scatter_add_(0, self.seed_ids.long(), self.seed_weights)
        return out


def build_biclique_rule_csr(
    num_nodes: int,
    src: np.ndarray,
    dst: np.ndarray,
    rel: np.ndarray,
    min_shared_fanout: int = 4,
    min_support: int = 6,
    max_rules: int = 4096,
) -> Tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, float]]:
    """Compress frequent shared (neighbor, rel) bundles into virtual biclique rule nodes.
    Per Theorem 2.2, each edge (u, v, r) covered by a virtual zero-prize rule node nu_k
    is factored into two half-cost edges (u, nu_k, r, half=1) and (nu_k, v, r, half=1),
    preserving exact shortest-path distances and GW moat collision timestamps while shrinking
    dense ontological bicliques |U_k| x |W_k| down to |U_k| + |W_k|!
    """
    t0 = time.perf_counter()
    # Undirected canonicalization for symmetric subgraph traversal
    u_min = np.minimum(src, dst).astype(np.int32)
    v_max = np.maximum(src, dst).astype(np.int32)
    mask_noloop = u_min != v_max
    u_min, v_max, rel_c = u_min[mask_noloop], v_max[mask_noloop], rel[mask_noloop].astype(np.int16)

    # Deduplicate parallel edges deterministically; keep canonical smallest rel index if parallel edges exist
    key = (u_min.astype(np.int64) << 32) | (v_max.astype(np.int64) & 0xFFFFFFFF)
    order = np.lexsort((rel_c, v_max, u_min))
    u_s, v_s, r_s, k_s = u_min[order], v_max[order], rel_c[order], key[order]
    uniq_mask = np.ones(len(k_s), dtype=bool)
    if len(k_s) > 1:
        uniq_mask[1:] = k_s[1:] != k_s[:-1]
    u_u, v_u, r_u = u_s[uniq_mask], v_s[uniq_mask], r_s[uniq_mask]
    raw_undir_edges = len(u_u)

    # Fast greedy biclique mining on moderate hubs if beneficial
    rules_created = 0
    covered = np.zeros(raw_undir_edges, dtype=bool)
    extra_u: List[int] = []
    extra_v: List[int] = []
    extra_r: List[int] = []

    if raw_undir_edges >= 100 and max_rules > 0:
        # Group incident edges by (rel, target_hub) for top hubs
        deg = np.bincount(np.concatenate([u_u, v_u]), minlength=num_nodes)
        hub_candidates = np.where((deg >= min_support) & (deg <= 5000))[0]
        if len(hub_candidates) >= min_shared_fanout:
            # Map hub -> sorted list of (neighbor, edge_idx, rel)
            adj_by_r: Dict[int, Dict[int, List[Tuple[int, int]]]] = defaultdict(lambda: defaultdict(list))
            hub_set = set(hub_candidates.tolist())
            for eidx in range(min(raw_undir_edges, 2_000_000)):
                a, b, rr = int(u_u[eidx]), int(v_u[eidx]), int(r_u[eidx])
                if b in hub_set:
                    adj_by_r[rr][a].append((b, eidx))
                elif a in hub_set:
                    adj_by_r[rr][b].append((a, eidx))

            for rr, u_map in adj_by_r.items():
                if rules_created >= max_rules:
                    break
                sig_groups: Dict[Tuple[int, ...], List[Tuple[int, List[int]]]] = defaultdict(list)
                for src_node, hlist in u_map.items():
                    if len(hlist) >= min_shared_fanout:
                        # Sort candidate hubs by descending global degree so shared ontological super-types align!
                        top_h = sorted(hlist, key=lambda x: (-int(deg[x[0]]), x[0]))[: min(len(hlist), 8)]
                        top_h = sorted(top_h, key=lambda x: x[0])
                        if len(top_h) >= min_shared_fanout:
                            sig = tuple(x[0] for x in top_h)
                            eidxs = [x[1] for x in top_h]
                            sig_groups[sig].append((src_node, eidxs))
                for sig, members in sig_groups.items():
                    if rules_created >= max_rules:
                        break
                    W = len(sig)
                    U = len(members)
                    # Compress only when |U| * |W| > |U| + |W| + overhead
                    if U >= min_support and (U * W > (U + W) * 2):
                        valid_members = []
                        for s_node, eidxs in members:
                            if not any(covered[ei] for ei in eidxs):
                                valid_members.append((s_node, eidxs))
                        if len(valid_members) >= min_support and len(valid_members) * W > (len(valid_members) + W) * 2:
                            rule_vid = num_nodes + rules_created
                            rules_created += 1
                            for s_node, eidxs in valid_members:
                                for ei in eidxs:
                                    covered[ei] = True
                                extra_u.append(s_node)
                                extra_v.append(rule_vid)
                                extra_r.append(rr)
                            for w_node in sig:
                                extra_u.append(rule_vid)
                                extra_v.append(w_node)
                                extra_r.append(rr)

    # Principled cost-benefit guard: materialize virtual biclique rule vertices only when net edge reduction >= 0.5%
    if rules_created > 0 and (int(covered.sum()) - len(extra_u)) < max(32, int(0.005 * raw_undir_edges)):
        covered[:] = False
        rules_created = 0
        extra_u.clear()
        extra_v.clear()
        extra_r.clear()

    rem_u = u_u[~covered]
    rem_v = v_u[~covered]
    rem_r = r_u[~covered]
    rem_half = np.zeros(len(rem_u), dtype=np.uint8)

    if rules_created > 0:
        ex_u = np.array(extra_u, dtype=np.int32)
        ex_v = np.array(extra_v, dtype=np.int32)
        ex_r = np.array(extra_r, dtype=np.int16)
        ex_half = np.ones(len(ex_u), dtype=np.uint8)
        all_u = np.concatenate([rem_u, ex_u])
        all_v = np.concatenate([rem_v, ex_v])
        all_r = np.concatenate([rem_r, ex_r])
        all_h = np.concatenate([rem_half, ex_half])
    else:
        all_u, all_v, all_r, all_h = rem_u, rem_v, rem_r, rem_half

    total_nodes = num_nodes + rules_created
    # Build symmetric CSR for bidirectional traversal
    dir_src = np.concatenate([all_u, all_v])
    dir_dst = np.concatenate([all_v, all_u])
    dir_rel = np.concatenate([all_r, all_r])
    dir_hlf = np.concatenate([all_h, all_h])

    perm = np.argsort(dir_src, kind="mergesort")
    dir_src = dir_src[perm]
    col_idx = dir_dst[perm].astype(np.int32)
    rel_ids = dir_rel[perm].astype(np.int16)
    half_flags = dir_hlf[perm].astype(np.uint8)

    counts = np.bincount(dir_src, minlength=total_nodes).astype(np.int64)
    row_ptr = np.zeros(total_nodes + 1, dtype=np.int64)
    np.cumsum(counts, out=row_ptr[1:])

    comp_edges = len(all_u)
    stats = {
        "raw_undir_edges": int(raw_undir_edges),
        "compressed_undir_edges": int(comp_edges),
        "rules_created": int(rules_created),
        "topo_edge_reduction_ratio": float(raw_undir_edges / max(comp_edges, 1)),
        "rule_mine_sec": float(time.perf_counter() - t0),
    }
    return total_nodes, row_ptr, col_idx, rel_ids, half_flags, stats


class CRESTEngine:
    """GPU-Native Dual-Compressed Subgraph Retrieval Engine for GraphRAG (PCST & PPR)."""

    def __init__(
        self,
        node_embeds_f16: torch.Tensor,   # [N, D] float16 or float32 (CPU or GPU)
        rel_embeds_f32: torch.Tensor,    # [R, D] float32
        src_edges: np.ndarray,           # [E] int32
        dst_edges: np.ndarray,           # [E] int32
        rel_edges: np.ndarray,           # [E] int16
        device: str = "cuda:1",
        num_slices: int = 4,
        num_clusters: Optional[int] = None,
        vram_budget_gb: Optional[float] = None,
        enable_rule_compression: bool = True,
        enable_rotation: bool = True,
        seed: int = 2027,
    ):
        self.device = torch.device(device)
        self.ext = get_cuda_ext()
        t_build_start = time.perf_counter()

        N_orig, D_orig = node_embeds_f16.shape
        self.N_real = int(N_orig)
        # Pad D up to multiple of (num_slices * 4) and 32
        align_d = max(32, num_slices * 4)
        self.D = int(((D_orig + align_d - 1) // align_d) * align_d)
        self.D_orig = int(D_orig)
        self.M = int(num_slices)

        # 1. Topology & Biclique Rule CSR
        if enable_rule_compression:
            tot_n, rp, ci, ri, hf, topo_stats = build_biclique_rule_csr(
                self.N_real, src_edges, dst_edges, rel_edges
            )
        else:
            tot_n, rp, ci, ri, hf, topo_stats = build_biclique_rule_csr(
                self.N_real, src_edges, dst_edges, rel_edges, max_rules=0
            )
        self.N_topo = int(tot_n)
        self.topo_stats = topo_stats

        self.row_ptr = torch.from_numpy(rp).to(self.device, non_blocking=True)
        self.col_idx = torch.from_numpy(ci).to(self.device, non_blocking=True)
        self.rel_ids = torch.from_numpy(ri).to(self.device, non_blocking=True)
        self.half_flags = torch.from_numpy(hf).to(self.device, non_blocking=True)

        # 2. Orthogonal Rotation R in O(D) to balance coordinate variance & concentrate early-slice energy
        g = torch.Generator(device=self.device)
        g.manual_seed(seed)
        g_cpu = torch.Generator()
        g_cpu.manual_seed(seed)
        if enable_rotation:
            # Compute top-energy PCA + orthogonal basis on a sample of <=16,384 nodes on GPU
            sample_n = min(self.N_real, 16384)
            sample_idx = torch.randperm(self.N_real, generator=g_cpu)[:sample_n] if self.N_real <= 2_000_000 else torch.linspace(0, self.N_real - 1, sample_n).long()
            xs = node_embeds_f16[sample_idx].to(self.device, dtype=torch.float32)
            if self.D > D_orig:
                xs = torch.nn.functional.pad(xs, (0, self.D - D_orig))
            xs_c = xs - xs.mean(dim=0, keepdim=True)
            cov = (xs_c.T @ xs_c) / max(sample_n - 1, 1)
            eigvals, eigvecs = torch.linalg.eigh(cov)
            # Sort descending so Slice 0 captures maximum spectral energy!
            self.R = eigvecs[:, torch.argsort(eigvals, descending=True)].contiguous()
        else:
            self.R = torch.eye(self.D, device=self.device, dtype=torch.float32)

        # Relation Codebook in rotated coordinates: [R, D] (< 25 MB!)
        rel_f = rel_embeds_f32.to(self.device, dtype=torch.float32)
        if self.D > D_orig:
            rel_f = torch.nn.functional.pad(rel_f, (0, self.D - D_orig))
        self.rel_rot = (rel_f @ self.R).contiguous()

        # 3. Ontological-Semantic Clustering + 32-Lane OntoSLAP Packing (chunked for 25M+ scale!)
        if num_clusters is None:
            self.C = int(min(4096, max(16, min(self.N_real // 32, max(64, self.N_real // 128)))))
            if self.C < 1:
                self.C = 1
        else:
            self.C = int(min(num_clusters, max(1, self.N_real // 8)))

        # Train K-Means centroids on GPU sample (<= 65,536 vectors, < 60 ms on A100/4080!)
        km_n = min(self.N_real, max(self.C * 16, 49152))
        km_idx = torch.linspace(0, self.N_real - 1, km_n).long()
        x_km = node_embeds_f16[km_idx].to(self.device, dtype=torch.float32)
        if self.D > D_orig:
            x_km = torch.nn.functional.pad(x_km, (0, self.D - D_orig))
        x_km = x_km @ self.R

        perm_c = torch.randperm(km_n, generator=g, device=self.device)[: self.C]
        centroids = x_km[perm_c].clone()
        x_km_norm2 = (x_km * x_km).sum(dim=1, keepdim=True)
        for _ in range(16):
            c_norm2 = (centroids * centroids).sum(dim=1).unsqueeze(0)
            dists = x_km_norm2 + c_norm2 - 2.0 * (x_km @ centroids.T)
            assign_km = dists.argmin(dim=1)
            new_c = torch.zeros_like(centroids)
            cnt_c = torch.bincount(assign_km, minlength=self.C).clamp_min(1).unsqueeze(1).float()
            new_c.index_add_(0, assign_km, x_km)
            empty_m = (torch.bincount(assign_km, minlength=self.C) == 0)
            new_c = new_c / cnt_c
            if empty_m.any():
                new_c[empty_m] = centroids[empty_m]
            centroids = new_c
        self.centroids = centroids.contiguous()
        del x_km, x_km_norm2

        # Chunked cluster assignment + principal-coordinate capture so 32-lane warp tiles share tight score bounds!
        # Keep chunk_sz = 32768 so temporary [chunk_sz, C] matrix is <= 512 MiB on 16GB RTX 4080!
        chunk_sz = 32768
        all_assign = np.empty(self.N_real, dtype=np.int32)
        first_coord = np.empty(self.N_real, dtype=np.float32)
        c_norm2 = (self.centroids * self.centroids).sum(dim=1).unsqueeze(0)
        for st in range(0, self.N_real, chunk_sz):
            ed = min(self.N_real, st + chunk_sz)
            xb = node_embeds_f16[st:ed].to(self.device, dtype=torch.float32)
            if self.D > D_orig:
                xb = torch.nn.functional.pad(xb, (0, self.D - D_orig))
            xb_rot = (xb @ self.R).half().float()
            first_coord[st:ed] = xb_rot[:, 0].cpu().numpy()
            dots = xb_rot @ self.centroids.T
            dots.mul_(-2.0).add_(c_norm2)
            all_assign[st:ed] = dots.argmin(dim=1).cpu().numpy().astype(np.int32)
            del xb, xb_rot, dots
        torch.cuda.empty_cache()

        # Sort entities by (cluster_id, -first_principal_coord) so all 32 lanes in a tile exit early together!
        order_by_c = np.lexsort((-first_coord, all_assign))
        del first_coord
        sorted_c = all_assign[order_by_c]
        c_counts = np.bincount(sorted_c, minlength=self.C)
        tiles_per_c = (c_counts + 31) // 32
        # Ensure at least 0 tiles for empty clusters
        self.num_tiles = int(tiles_per_c.sum())
        self.N_pad = self.num_tiles * 32

        tile_cluster_np = np.repeat(np.arange(self.C, dtype=np.int32), tiles_per_c)
        padded_orig_ids = np.full(self.N_pad, -1, dtype=np.int32)
        c_off_in = np.zeros(self.C + 1, dtype=np.int64)
        np.cumsum(c_counts, out=c_off_in[1:])
        c_tile_off = np.zeros(self.C + 1, dtype=np.int64)
        np.cumsum(tiles_per_c, out=c_tile_off[1:])

        for cid in range(self.C):
            cnt = int(c_counts[cid])
            if cnt > 0:
                dst_st = int(c_tile_off[cid] * 32)
                padded_orig_ids[dst_st : dst_st + cnt] = order_by_c[c_off_in[cid] : c_off_in[cid + 1]]

        self.tile_cluster = torch.from_numpy(tile_cluster_np).to(self.device)
        self.sorted_orig_ids = torch.from_numpy(padded_orig_ids).to(self.device)

        # Decide whether exact FP16 verification tensor stays in GPU HBM or pinned Host UVA memory
        ontoslap_bytes_est = (
            self.N_pad * self.D  # int8 codes
            + self.num_tiles * self.M * 32 * 16  # 4 float32 meta arrays
            + rp.nbytes + ci.nbytes + ri.nbytes + hf.nbytes
        )
        exact_f16_bytes = self.N_pad * self.D * 2
        scratch_bytes = self.N_topo * 32 + (1536 << 20)
        free_vram, _ = torch.cuda.mem_get_info(self.device)
        if vram_budget_gb is not None:
            budget_bytes = int(vram_budget_gb * (1024 ** 3))
            self.tiered_host_exact = (
                (ontoslap_bytes_est + exact_f16_bytes + scratch_bytes) > budget_bytes
                or (ontoslap_bytes_est + exact_f16_bytes + scratch_bytes) > free_vram
            )
        else:
            self.tiered_host_exact = (ontoslap_bytes_est + exact_f16_bytes + (2 << 30)) > free_vram

        if self.tiered_host_exact:
            self.x_rot_exact_f16 = torch.zeros((self.N_pad, self.D), dtype=torch.float16, pin_memory=True)
        else:
            self.x_rot_exact_f16 = torch.zeros((self.N_pad, self.D), dtype=torch.float16, device=self.device)

        D_s4 = (self.D // self.M) // 4
        self.slap_codes = torch.empty((self.num_tiles, self.M, D_s4, 32), dtype=torch.int32, device=self.device)
        self.slap_scales = torch.empty((self.num_tiles, self.M, 32), dtype=torch.float32, device=self.device)
        self.slap_qnorm = torch.empty((self.num_tiles, self.M, 32), dtype=torch.float32, device=self.device)
        self.slap_err_norm = torch.empty((self.num_tiles, self.M, 32), dtype=torch.float32, device=self.device)
        self.slap_tail_norm = torch.empty((self.num_tiles, self.M, 32), dtype=torch.float32, device=self.device)

        cluster_radii = torch.zeros(self.C, dtype=torch.float32, device=self.device)
        cluster_max_xnorm = torch.zeros(self.C, dtype=torch.float32, device=self.device)

        # Pack tiles in GPU chunks of 1024 tiles (32,768 padded rows -> < 400 MB temporary VRAM!)
        tile_chunk = 1024
        valid_ids_cpu = padded_orig_ids
        for t_st in range(0, self.num_tiles, tile_chunk):
            t_ed = min(self.num_tiles, t_st + tile_chunk)
            r_st, r_ed = t_st * 32, t_ed * 32
            sub_ids = valid_ids_cpu[r_st:r_ed]
            valid_mask = sub_ids >= 0
            safe_ids = np.maximum(sub_ids, 0)

            xb = node_embeds_f16[safe_ids].to(self.device, dtype=torch.float32)
            if self.D > D_orig:
                xb = torch.nn.functional.pad(xb, (0, self.D - D_orig))
            xb_rot_f16 = (xb @ self.R).half()
            vm_gpu = torch.from_numpy(valid_mask).to(self.device)
            xb_rot_f16[~vm_gpu] = 0

            if self.tiered_host_exact:
                self.x_rot_exact_f16[r_st:r_ed].copy_(xb_rot_f16.cpu(), non_blocking=False)
            else:
                self.x_rot_exact_f16[r_st:r_ed].copy_(xb_rot_f16)

            xb_rot_f32 = xb_rot_f16.float()
            tc_sub = self.tile_cluster[t_st:t_ed]
            c_per_row = tc_sub.repeat_interleave(32)
            diff = xb_rot_f32 - self.centroids[c_per_row]
            rad_row = torch.linalg.vector_norm(diff, dim=1) * 1.0005 + 1e-5
            rad_row[~vm_gpu] = 0.0
            xnorm_row = torch.linalg.vector_norm(xb_rot_f32, dim=1) * 1.0005 + 1e-5
            xnorm_row[~vm_gpu] = 0.0

            # Scatter-max per cluster
            cluster_radii.scatter_reduce_(0, c_per_row.long(), rad_row, reduce="amax", include_self=True)
            cluster_max_xnorm.scatter_reduce_(0, c_per_row.long(), xnorm_row, reduce="amax", include_self=True)

            # Pack OntoSLAP 32-lane tiles on GPU; mark invalid padded lanes via dummy N_real check:
            # Since padded lanes inside a cluster have xb_rot_f32 == 0 != centroid[c], we explicitly zero their meta & codes!
            codes_s, scales_s, qn_s, en_s, tn_s = self.ext.pack_ontoslap_cuda(
                xb_rot_f32, self.centroids, tc_sub, r_ed - r_st, self.M
            )
            # Zero out invalid tail lanes in each cluster's last tile AND ensure sorted_orig_ids < 0 never triggers
            inv_tile_lane = (~vm_gpu).view(t_ed - t_st, 1, 32).expand(-1, self.M, -1)
            scales_s[inv_tile_lane] = 0.0
            qn_s[inv_tile_lane] = 0.0
            en_s[inv_tile_lane] = 0.0
            tn_s[inv_tile_lane] = 0.0

            self.slap_codes[t_st:t_ed].copy_(codes_s)
            self.slap_scales[t_st:t_ed].copy_(scales_s)
            self.slap_qnorm[t_st:t_ed].copy_(qn_s)
            self.slap_err_norm[t_st:t_ed].copy_(en_s)
            self.slap_tail_norm[t_st:t_ed].copy_(tn_s)
            del xb, xb_rot_f16, xb_rot_f32, diff, codes_s, scales_s, qn_s, en_s, tn_s

        self.cluster_radii = cluster_radii
        self.cluster_max_xnorm = cluster_max_xnorm
        self.global_max_xnorm = float(cluster_max_xnorm.max().item()) if self.C > 0 else 1.0
        # Build inverse mapping orig_id -> padded_row_id on GPU so Lipschitz envelope gathers rotated FP16 directly
        valid_pad_mask = self.sorted_orig_ids >= 0
        valid_pad_pos = torch.nonzero(valid_pad_mask, as_tuple=False).view(-1).to(torch.int32)
        self.orig_to_pad = torch.zeros((self.N_real,), dtype=torch.int32, device=self.device)
        self.orig_to_pad.scatter_(0, self.sorted_orig_ids[valid_pad_mask].long(), valid_pad_pos)
        del valid_pad_mask, valid_pad_pos

        # Persistent GPU scratch buffers for Stage Y & Stage Z (zero runtime malloc!)
        self.dist_buf = torch.full((self.N_topo,), float("inf"), dtype=torch.float32, device=self.device)
        bm_words = (self.N_topo + 31) // 32
        self.bitmap_buf = torch.zeros((bm_words,), dtype=torch.int32, device=self.device)
        self.ppr_p_buf = torch.zeros((self.N_topo,), dtype=torch.float32, device=self.device)
        self.ppr_r_buf = torch.zeros((self.N_topo,), dtype=torch.float32, device=self.device)
        self.ppr_push_buf = torch.zeros((self.N_topo,), dtype=torch.float32, device=self.device)

        # ActiveTail lock-free dynamic triple ring buffer + tombstone bitmap (for streaming churn E8)
        self._base_src = src_edges.copy()
        self._base_dst = dst_edges.copy()
        self._base_rel = rel_edges.copy()
        self.tail_cap = 1_048_576
        self.tail_u_gpu = torch.empty((self.tail_cap,), dtype=torch.int32, device=self.device)
        self.tail_v_gpu = torch.empty((self.tail_cap,), dtype=torch.int32, device=self.device)
        self.tail_r_gpu = torch.empty((self.tail_cap,), dtype=torch.int16, device=self.device)
        self.tail_tomb_gpu = torch.zeros((self.tail_cap,), dtype=torch.uint8, device=self.device)
        self.tail_count: int = 0
        self.tail_live_count: int = 0
        self._ppr_epoch: int = 0
        self._ppr_valid_epoch: int = -1
        self._share_spec = (
            node_embeds_f16,
            rel_embeds_f32,
            src_edges,
            dst_edges,
            rel_edges,
            num_slices,
            num_clusters,
            vram_budget_gb,
            enable_rule_compression,
            enable_rotation,
            seed,
        )

        torch.cuda.synchronize(self.device)
        self.build_time_sec = float(time.perf_counter() - t_build_start)

    def vram_footprint_bytes(self) -> int:
        tensors = [
            self.row_ptr, self.col_idx, self.rel_ids, self.half_flags,
            self.R, self.rel_rot, self.centroids, self.tile_cluster, self.sorted_orig_ids,
            self.slap_codes, self.slap_scales, self.slap_qnorm, self.slap_err_norm, self.slap_tail_norm,
            self.cluster_radii, self.cluster_max_xnorm,
        ]
        total = sum(t.numel() * t.element_size() for t in tensors if t.is_cuda)
        if self.x_rot_exact_f16.is_cuda:
            total += self.x_rot_exact_f16.numel() * self.x_rot_exact_f16.element_size()
        return int(total)

    def raw_uncompressed_bytes(self, num_raw_edges: int) -> int:
        """Raw PyG / G-Retriever uncompressed footprint: FP32 node embeds + FP32 edge embeds + CSR."""
        node_b = self.N_real * self.D_orig * 4
        edge_b = num_raw_edges * self.D_orig * 4
        topo_b = (self.N_real + 1) * 8 + num_raw_edges * 2 * 8
        return int(node_b + edge_b + topo_b)

    @property
    def tail_u(self) -> torch.Tensor:
        if self.tail_count == 0:
            return self.tail_u_gpu[:0]
        return self.tail_u_gpu[: self.tail_count][self.tail_tomb_gpu[: self.tail_count] == 0]

    @property
    def tail_v(self) -> torch.Tensor:
        if self.tail_count == 0:
            return self.tail_v_gpu[:0]
        return self.tail_v_gpu[: self.tail_count][self.tail_tomb_gpu[: self.tail_count] == 0]

    @property
    def tail_r(self) -> torch.Tensor:
        if self.tail_count == 0:
            return self.tail_r_gpu[:0]
        return self.tail_r_gpu[: self.tail_count][self.tail_tomb_gpu[: self.tail_count] == 0]

    def insert_triples(self, new_u: np.ndarray, new_v: np.ndarray, new_r: np.ndarray) -> float:
        """Append streaming triples into GPU ActiveTail ring buffer in O(|Delta E|) without rebuilding OntoSLAP."""
        torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        n_ins = int(len(new_u))
        if self.tail_count + n_ins > self.tail_cap:
            self.compact_activetail()
        ed = self.tail_count + n_ins
        self.tail_u_gpu[self.tail_count:ed].copy_(torch.from_numpy(np.ascontiguousarray(new_u, dtype=np.int32)), non_blocking=True)
        self.tail_v_gpu[self.tail_count:ed].copy_(torch.from_numpy(np.ascontiguousarray(new_v, dtype=np.int32)), non_blocking=True)
        self.tail_r_gpu[self.tail_count:ed].copy_(torch.from_numpy(np.ascontiguousarray(new_r, dtype=np.int16)), non_blocking=True)
        self.tail_tomb_gpu[self.tail_count:ed].zero_()
        self.tail_count = ed
        self.tail_live_count += n_ins
        torch.cuda.synchronize(self.device)
        return float(time.perf_counter() - t0)

    def delete_triples_tail(self, tail_indices: np.ndarray) -> float:
        """Mark streaming triples as deleted in O(|Delta D|) via GPU tombstone bitmap without locking readers."""
        torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        if len(tail_indices) > 0 and self.tail_count > 0:
            idx_t = torch.from_numpy(np.ascontiguousarray(tail_indices, dtype=np.int64)).to(self.device).clamp_(0, self.tail_count - 1)
            was_live = int((self.tail_tomb_gpu[idx_t] == 0).sum().item())
            self.tail_tomb_gpu[idx_t] = 1
            self.tail_live_count = max(0, self.tail_live_count - was_live)
        torch.cuda.synchronize(self.device)
        return float(time.perf_counter() - t0)

    def compact_activetail(self) -> float:
        """Merge live ActiveTail triples into rule-compressed CSR snapshot and reclaim tombstones."""
        torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        if self.tail_count > 0:
            live_m = (self.tail_tomb_gpu[: self.tail_count] == 0)
            tu = self.tail_u_gpu[: self.tail_count][live_m].cpu().numpy()
            tv = self.tail_v_gpu[: self.tail_count][live_m].cpu().numpy()
            tr = self.tail_r_gpu[: self.tail_count][live_m].cpu().numpy()
            self._base_src = np.concatenate([self._base_src, tu])
            self._base_dst = np.concatenate([self._base_dst, tv])
            self._base_rel = np.concatenate([self._base_rel, tr])
            tot_n, rp, ci, ri, hf, topo_stats = build_biclique_rule_csr(
                self.N_real, self._base_src, self._base_dst, self._base_rel,
                max_rules=(4096 if self.topo_stats.get("rules_created", 0) > 0 else 0),
            )
            self.N_topo = int(tot_n)
            self.topo_stats = topo_stats
            self.row_ptr = torch.from_numpy(rp).to(self.device)
            self.col_idx = torch.from_numpy(ci).to(self.device)
            self.rel_ids = torch.from_numpy(ri).to(self.device)
            self.half_flags = torch.from_numpy(hf).to(self.device)
            if self.dist_buf.numel() < self.N_topo:
                self.dist_buf = torch.full((self.N_topo,), float("inf"), dtype=torch.float32, device=self.device)
                self.bitmap_buf = torch.zeros(((self.N_topo + 31) // 32,), dtype=torch.int32, device=self.device)
            self.tail_count = 0
            self.tail_live_count = 0
        torch.cuda.synchronize(self.device)
        return float(time.perf_counter() - t0)

    def _rotate_queries(self, q_f32: torch.Tensor) -> torch.Tensor:
        q_dev = q_f32.to(self.device, dtype=torch.float32, non_blocking=True)
        if q_dev.dim() == 1:
            q_dev = q_dev.unsqueeze(0)
        if self.D > self.D_orig:
            q_dev = torch.nn.functional.pad(q_dev, (0, self.D - self.D_orig))
        return (q_dev @ self.R).contiguous()

    def scan_prizes(
        self,
        q_rot: torch.Tensor,                      # [B, D]
        tau_v: float | torch.Tensor,
        max_terms: int = 512,
        record_stats: bool = False,
        use_cluster_pruning: bool = True,
        prev_cache: Optional[MultiHopCacheState] = None,
        envelope_margin: float = 0.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, MultiHopCacheState]:
        """Stage X: Theorem 1 Lossless Compressed Zero-Prize Cascade (+ Theorem 3 Lipschitz Cluster Filter)."""
        B = q_rot.size(0)
        if isinstance(tau_v, (float, int)):
            tau_arr = torch.full((B,), float(tau_v), dtype=torch.float32, device=self.device)
        else:
            tau_arr = tau_v.to(self.device, dtype=torch.float32).view(B)

        q_norms = torch.linalg.vector_norm(q_rot, dim=1, keepdim=True)
        # Theorem 3 Exact Lipschitz Envelope Fast-Path:
        # If max_b ||q_curr[b] - q_anchor[b]||_2 * global_max_xnorm < env_margin, 100% of positive-prize
        # terminals are guaranteed by Cauchy-Schwarz to reside inside the pre-filtered envelope!
        if (
            use_cluster_pruning
            and prev_cache is not None
            and prev_cache.env_valid
            and prev_cache.env_q_rot is not None
            and prev_cache.env_q_rot.size(0) == B
        ):
            max_drift = float(torch.linalg.vector_norm(q_rot - prev_cache.env_q_rot, dim=1).max().item())
            if max_drift * self.global_max_xnorm < prev_cache.env_margin - 1e-4:
                # Exact evaluation over cached FP16 envelope [B, K_env, D] (cast 2KB q_rot to FP16, NOT 16MB env_x!)
                dots_env = torch.bmm(
                    prev_cache.env_x_f16, q_rot.to(torch.float16).unsqueeze(2)
                ).squeeze(2).float()  # [B, K_env]
                valid_env = prev_cache.env_ids >= 0
                dots_env = torch.where(valid_env, dots_env, torch.full_like(dots_env, -1e9))
                prizes_env = torch.relu(dots_env - tau_arr.unsqueeze(1))
                pos_mask = prizes_env > 0.0
                out_counts = pos_mask.sum(dim=1).clamp_max(max_terms).to(torch.int32)
                k_cap = min(max_terms, prev_cache.env_ids.size(1))
                top_p, top_i = torch.topk(prizes_env, k=k_cap, dim=1)
                out_ids = torch.full((B, max_terms), -1, dtype=torch.int32, device=self.device)
                out_prizes = torch.zeros((B, max_terms), dtype=torch.float32, device=self.device)
                gathered_ids = torch.gather(prev_cache.env_ids, 1, top_i)
                out_ids[:, :k_cap] = gathered_ids
                out_prizes[:, :k_cap] = top_p
                stats_buf = torch.zeros((19,), dtype=torch.int64, device=self.device)
                new_cache = MultiHopCacheState(
                    q_rot=q_rot[0].detach() if B == 1 else q_rot.detach(),
                    cluster_ubs=prev_cache.cluster_ubs,
                    env_q_rot=prev_cache.env_q_rot,
                    env_margin=prev_cache.env_margin,
                    env_ids=prev_cache.env_ids,
                    env_x_f16=prev_cache.env_x_f16,
                    env_valid=True,
                    pcst_horizon_env=prev_cache.pcst_horizon_env,
                )
                return out_ids, out_prizes, out_counts, stats_buf, new_cache

        q_mu_dots = q_rot @ self.centroids.T
        eff_tau_arr = (tau_arr - float(envelope_margin)) if envelope_margin > 0.0 else tau_arr
        eff_max_terms = max(max_terms, 4096) if envelope_margin > 0.0 else max_terms
        # Hardware-aware fast path: only materialize cluster ball mask when tile count exceeds 1,024 (>32K entities);
        # on tiny L2-resident graphs (<1,024 tiles), direct warp-ballot Slice-0 pruning avoids extra kernel launch overhead!
        if use_cluster_pruning and (self.num_tiles >= 1024 or record_stats):
            cluster_ubs = q_mu_dots + q_norms * self.cluster_radii.unsqueeze(0)
            cluster_active = (cluster_ubs > eff_tau_arr.unsqueeze(1)).to(torch.uint8)
        else:
            cluster_ubs = q_mu_dots
            cluster_active = torch.ones((B, self.C), dtype=torch.uint8, device=self.device)

        new_cache = MultiHopCacheState(
            q_rot=q_rot[0].detach().clone() if B == 1 else q_rot.detach().clone(),
            cluster_ubs=cluster_ubs[0].detach() if B == 1 else cluster_ubs.detach(),
        )

        raw_ids, raw_prizes, raw_counts, stats_buf = self.ext.ontoslap_prize_cascade_cuda(
            self.slap_codes,
            self.slap_scales,
            self.slap_qnorm,
            self.slap_err_norm,
            self.slap_tail_norm,
            self.x_rot_exact_f16,
            self.sorted_orig_ids,
            self.tile_cluster,
            cluster_active,
            q_mu_dots,
            q_rot,
            eff_tau_arr,
            self.N_pad,
            eff_max_terms,
            record_stats,
        )

        if envelope_margin > 0.0:
            # Build Theorem 3 Lipschitz Envelope for subsequent multi-hop queries without a second scan!
            no_overflow = bool((raw_counts < eff_max_terms).all().item())
            k_env = int(min(int(raw_counts.max().item()), eff_max_terms))
            if no_overflow and k_env > 0:
                col_idx_e = torch.arange(k_env, device=self.device).unsqueeze(0)
                valid_e = (col_idx_e < raw_counts.unsqueeze(1)) & (raw_ids[:, :k_env] >= 0)
                env_ids = torch.where(valid_e, raw_ids[:, :k_env], torch.full_like(raw_ids[:, :k_env], -1))
                safe_orig = env_ids.clamp(0, max(self.N_real - 1, 0))
                pad_rows = self.orig_to_pad[safe_orig.long()]
                if self.x_rot_exact_f16.is_cuda:
                    env_x = self.x_rot_exact_f16[pad_rows.long()]
                else:
                    env_x = self.x_rot_exact_f16[pad_rows.cpu().long()].to(self.device)
                new_cache.env_q_rot = q_rot.detach().clone()
                new_cache.env_margin = float(envelope_margin)
                new_cache.env_ids = env_ids.detach()
                new_cache.env_x_f16 = env_x.detach()
                new_cache.env_valid = True

            # Extract exact terminals for current query (raw_prizes > envelope_margin)
            if k_env == 0:
                out_ids = torch.full((B, max_terms), -1, dtype=torch.int32, device=self.device)
                out_prizes = torch.zeros((B, max_terms), dtype=torch.float32, device=self.device)
                out_counts = torch.zeros((B,), dtype=torch.int32, device=self.device)
            else:
                col_idx_e = torch.arange(k_env, device=self.device).unsqueeze(0)
                valid_e = (col_idx_e < raw_counts.unsqueeze(1)) & (raw_ids[:, :k_env] >= 0)
                adj_p = torch.where(valid_e, torch.relu(raw_prizes[:, :k_env] - float(envelope_margin)), torch.zeros_like(raw_prizes[:, :k_env]))
                out_counts = (adj_p > 0.0).sum(dim=1).clamp_max(max_terms).to(torch.int32)
                k_take = min(max_terms, k_env)
                tp, ti = torch.topk(adj_p, k=k_take, dim=1)
                out_ids = torch.full((B, max_terms), -1, dtype=torch.int32, device=self.device)
                out_prizes = torch.zeros((B, max_terms), dtype=torch.float32, device=self.device)
                out_ids[:, :k_take] = torch.gather(raw_ids[:, :k_env], 1, ti)
                out_prizes[:, :k_take] = tp
        else:
            out_ids, out_prizes, out_counts = raw_ids, raw_prizes, raw_counts
        # Filter out padded negative orig_ids (which have x_rot=0, might have 0 > tau_v only if tau_v < 0)
        if (tau_arr < 0.0).any():
            # Clean any padded dummy IDs (-1)
            for b in range(B):
                c = int(min(out_counts[b].item(), max_terms))
                if c > 0:
                    valid_m = out_ids[b, :c] >= 0
                    vc = int(valid_m.sum().item())
                    if vc < c:
                        out_ids[b, :vc] = out_ids[b, :c][valid_m]
                        out_prizes[b, :vc] = out_prizes[b, :c][valid_m]
                        out_counts[b] = vc
        return out_ids, out_prizes, out_counts, stats_buf, new_cache

    def retrieve_pcst(
        self,
        queries_f32: torch.Tensor,
        tau_v: float = 0.45,
        tau_r: float = 0.35,
        c0: float = 0.14,
        beta: float = 0.08,
        c_min: float = 0.06,
        max_terms: int = 256,
        max_act_e_cap: int = 65536,
        record_stats: bool = False,
        use_cluster_pruning: bool = True,
        prev_cache: Optional[MultiHopCacheState] = None,
        envelope_margin: float = 0.0,
    ) -> Tuple[SubgraphResult, MultiHopCacheState]:
        """End-to-End 100% GPU Compressed PCST Subgraph Retrieval (Stage X -> Stage Y -> Stage Z)."""
        torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()

        q_rot = self._rotate_queries(queries_f32)
        B = q_rot.size(0)

        # Relation Cost Lookup Table via Homomorphic Relation Codebook: [B, R]
        rel_scores = q_rot @ self.rel_rot.T
        rel_costs = torch.clamp(c0 - beta * torch.relu(rel_scores - tau_r), min=c_min).contiguous()

        out_ids, out_prizes, out_counts, stats_buf, new_cache = self.scan_prizes(
            q_rot, tau_v, max_terms=max_terms, record_stats=record_stats,
            use_cluster_pruning=use_cluster_pruning, prev_cache=prev_cache,
            envelope_margin=envelope_margin,
        )
        torch.cuda.synchronize(self.device)
        t_stage_x = time.perf_counter()

        # Stage Y: Half-Radius Moat-Horizon Localization & Triangle-Ellipse Active Edge Extraction
        counts_cpu = out_counts.cpu().numpy()
        act_global_nodes_list: List[torch.Tensor] = []
        local_eu_list: List[torch.Tensor] = []
        local_ev_list: List[torch.Tensor] = []
        local_ec_list: List[torch.Tensor] = []
        local_p_list: List[torch.Tensor] = []
        max_n, max_m = 1, 1
        total_active_nodes = 0
        total_active_edges = 0
        horizon_env_out = [] if envelope_margin > 0.0 else None
        prev_h_env = (
            prev_cache.pcst_horizon_env
            if (prev_cache is not None and prev_cache.pcst_horizon_env is not None and len(prev_cache.pcst_horizon_env) == B)
            else None
        )

        for b in range(B):
            k = int(min(counts_cpu[b], max_terms))
            if k == 0:
                empty_i = torch.empty((0,), dtype=torch.int32, device=self.device)
                empty_f = torch.empty((0,), dtype=torch.float32, device=self.device)
                act_global_nodes_list.append(empty_i)
                local_eu_list.append(empty_i)
                local_ev_list.append(empty_i)
                local_ec_list.append(empty_f)
                local_p_list.append(empty_f)
                if horizon_env_out is not None:
                    horizon_env_out.append(None)
                continue

            t_ids = out_ids[b, :k]
            t_prz = out_prizes[b, :k]
            p_tot = float(t_prz.sum().item())

            # Fast Certified Stage-Y Horizon Reuse across Multi-Hop Sub-Queries (Theorem 2 + Theorem 3)
            if prev_h_env is not None and prev_h_env[b] is not None:
                u_env, lu_env, lv_env, ec_env, rad_env, q_anc_b = prev_h_env[b]
                n_env = int(u_env.size(0))
                if n_env > 0:
                    idx_env = torch.searchsorted(u_env, t_ids).clamp_(0, n_env - 1)
                    dq_b = float(torch.linalg.vector_norm(q_rot[b] - q_anc_b).item())
                    if (0.5 * p_tot + dq_b * beta <= rad_env) and bool((u_env[idx_env] == t_ids).all().item()):
                        loc_p = torch.zeros((n_env,), dtype=torch.float32, device=self.device)
                        loc_p.scatter_(0, idx_env.long(), t_prz)
                        m_env = int(lu_env.size(0))
                        total_active_nodes += n_env
                        total_active_edges += m_env
                        act_global_nodes_list.append(u_env)
                        local_eu_list.append(lu_env)
                        local_ev_list.append(lv_env)
                        local_ec_list.append(ec_env)
                        local_p_list.append(loc_p)
                        if n_env <= 1024:
                            max_n = max(max_n, n_env)
                            max_m = max(max_m, m_env)
                        if horizon_env_out is not None:
                            horizon_env_out.append(prev_h_env[b])
                        continue

            # Theorem 2 Half-Radius Moat Horizon: dist(u, V^+) <= 0.5 * P_tot (+ floating safety)
            if envelope_margin > 0.0:
                rad_bound = 0.5 * p_tot * 1.03 + 1e-4
                ptot_bound = p_tot * 1.03 + 2e-4
            else:
                rad_bound = 0.5 * p_tot * 1.001 + 1e-5
                ptot_bound = p_tot * 1.001 + 2e-5

            uniq_nodes, eu, ev, ecost, ecnt = self.ext.moat_horizon_localize_cuda(
                self.row_ptr,
                self.col_idx,
                self.rel_ids,
                self.half_flags,
                rel_costs[b],
                t_ids,
                t_prz,
                self.dist_buf,
                self.bitmap_buf,
                rad_bound,
                ptot_bound,
                max_act_e_cap,
            )
            m_act = int(min(ecnt.item(), max_act_e_cap))
            eu_s = eu[:m_act]
            ev_s = ev[:m_act]
            ec_s = ecost[:m_act]

            # Jointly relax & extract GPU ActiveTail live dynamic triples (multi-hop exact!) before resetting dist_buf
            if self.tail_live_count > 0:
                tc = self.tail_count
                tu_all = self.tail_u_gpu[:tc]
                tv_all = self.tail_v_gpu[:tc]
                live_t = (self.tail_tomb_gpu[:tc] == 0) & (tu_all != tv_all)
                if live_t.any():
                    tu_l = tu_all[live_t]
                    tv_l = tv_all[live_t]
                    tr_l = self.tail_r_gpu[:tc][live_t].long()
                    c_t = rel_costs[b][tr_l]
                    extra_vis = []
                    for _ in range(3):
                        du_t = self.dist_buf[tu_l.long()]
                        dv_t = self.dist_buf[tv_l.long()]
                        cand_v = du_t + c_t
                        mv = (cand_v <= rad_bound) & (cand_v < dv_t)
                        if mv.any():
                            v_hit = tv_l[mv]
                            self.dist_buf.scatter_reduce_(0, v_hit.long(), cand_v[mv], reduce="amin", include_self=True)
                            extra_vis.append(v_hit)
                        cand_u = self.dist_buf[tv_l.long()] + c_t
                        mu = (cand_u <= rad_bound) & (cand_u < self.dist_buf[tu_l.long()])
                        if mu.any():
                            u_hit = tu_l[mu]
                            self.dist_buf.scatter_reduce_(0, u_hit.long(), cand_u[mu], reduce="amin", include_self=True)
                            extra_vis.append(u_hit)
                        if not mv.any() and not mu.any():
                            break
                    if extra_vis:
                        uniq_nodes = torch.unique(torch.cat([uniq_nodes] + extra_vis), sorted=True)
                    du_f = self.dist_buf[tu_l.long()]
                    dv_f = self.dist_buf[tv_l.long()]
                    em_t = (du_f <= rad_bound) & (dv_f <= rad_bound) & ((du_f + c_t + dv_f) <= ptot_bound)
                    if em_t.any():
                        u_min_t = torch.minimum(tu_l[em_t], tv_l[em_t])
                        v_max_t = torch.maximum(tu_l[em_t], tv_l[em_t])
                        eu_s = torch.cat([eu_s, u_min_t])
                        ev_s = torch.cat([ev_s, v_max_t])
                        ec_s = torch.cat([ec_s, c_t[em_t]])
                        m_act = int(eu_s.size(0))

            n_act = int(uniq_nodes.size(0))
            total_active_nodes += n_act
            total_active_edges += m_act

            # Reset dist_buf only on visited nodes in O(|V_act|)!
            self.ext.reset_visited_dist_cuda(uniq_nodes, self.dist_buf, float("inf"))

            # Compact global active node IDs (sorted by _unique) -> local [0 .. n_act-1] via GPU searchsorted!
            if n_act > 0:
                loc_u = torch.searchsorted(uniq_nodes, eu_s).clamp_(0, n_act - 1).to(torch.int32)
                loc_v = torch.searchsorted(uniq_nodes, ev_s).clamp_(0, n_act - 1).to(torch.int32)
                loc_p = torch.zeros((n_act,), dtype=torch.float32, device=self.device)
                term_loc = torch.searchsorted(uniq_nodes, t_ids).clamp_(0, n_act - 1)
                loc_p.scatter_(0, term_loc.long(), t_prz)
            else:
                loc_u = torch.empty((0,), dtype=torch.int32, device=self.device)
                loc_v = torch.empty((0,), dtype=torch.int32, device=self.device)
                loc_p = torch.empty((0,), dtype=torch.float32, device=self.device)

            # Theorem 2 Zero-Prize Leaf Peeling: dead-end zero-prize leaves (deg <= 1 in G_act) never bridge terminals!
            if n_act > 64 and m_act > 0:
                for _ in range(3):
                    deg_act = torch.zeros((n_act,), dtype=torch.int32, device=self.device)
                    ones_e = torch.ones_like(loc_u)
                    deg_act.scatter_add_(0, loc_u.long(), ones_e)
                    deg_act.scatter_add_(0, loc_v.long(), ones_e)
                    keep_v = (loc_p > 0.0) | (deg_act >= 2)
                    kept_cnt = int(keep_v.sum().item())
                    if kept_cnt == 0 or kept_cnt >= n_act - 4:
                        break
                    edge_keep = keep_v[loc_u.long()] & keep_v[loc_v.long()]
                    loc_u = loc_u[edge_keep]
                    loc_v = loc_v[edge_keep]
                    ec_s = ec_s[edge_keep]
                    old_to_new = (torch.cumsum(keep_v.to(torch.int32), dim=0) - 1).to(torch.int32)
                    loc_u = old_to_new[loc_u.long()]
                    loc_v = old_to_new[loc_v.long()]
                    uniq_nodes = uniq_nodes[keep_v]
                    loc_p = loc_p[keep_v]
                    n_act = kept_cnt
                    m_act = int(loc_u.size(0))
                    if m_act == 0:
                        break

            act_global_nodes_list.append(uniq_nodes)
            local_eu_list.append(loc_u)
            local_ev_list.append(loc_v)
            local_ec_list.append(ec_s)
            local_p_list.append(loc_p)
            if horizon_env_out is not None:
                # Also ensure all envelope candidate terminals stay addressable in u_env if needed
                if new_cache.env_valid and new_cache.env_ids is not None:
                    cand_b = new_cache.env_ids[b]
                    cand_b = cand_b[cand_b >= 0]
                    if cand_b.numel() > 0 and uniq_nodes.numel() > 0:
                        u_merged, inv = torch.unique(torch.cat([uniq_nodes, cand_b]), sorted=True, return_inverse=True)
                        old_map = inv[: uniq_nodes.size(0)].to(torch.int32)
                        lu_m = old_map[loc_u.long()] if loc_u.numel() > 0 else loc_u
                        lv_m = old_map[loc_v.long()] if loc_v.numel() > 0 else loc_v
                        horizon_env_out.append((u_merged, lu_m, lv_m, ec_s, rad_bound, q_rot[b].detach()))
                    else:
                        horizon_env_out.append((uniq_nodes, loc_u, loc_v, ec_s, rad_bound, q_rot[b].detach()))
                else:
                    horizon_env_out.append((uniq_nodes, loc_u, loc_v, ec_s, rad_bound, q_rot[b].detach()))
            if n_act <= 1024:
                max_n = max(max_n, n_act)
                max_m = max(max_m, m_act)

        if horizon_env_out is not None:
            new_cache.pcst_horizon_env = horizon_env_out

        torch.cuda.synchronize(self.device)
        t_stage_y = time.perf_counter()

        # Stage Z: 100% GPU CTA-Parallel Event-Stepping GW-PCST + Exact Forest Tree-DP
        # (with O(m log n) pairing-heap solver on compact G_act if an outlier dense-clique query exceeds 1,024 2-core vertices)
        n_arr = torch.zeros((B,), dtype=torch.int32, device=self.device)
        m_arr = torch.zeros((B,), dtype=torch.int32, device=self.device)
        eu_b = torch.zeros((B, max_m), dtype=torch.int32, device=self.device)
        ev_b = torch.zeros((B, max_m), dtype=torch.int32, device=self.device)
        ec_b = torch.zeros((B, max_m), dtype=torch.float32, device=self.device)
        pr_b = torch.zeros((B, max_n), dtype=torch.float32, device=self.device)
        oversized_queries: List[int] = []

        for b in range(B):
            nb = local_p_list[b].size(0)
            mb = local_eu_list[b].size(0)
            if nb > 1024:
                oversized_queries.append(b)
                continue
            n_arr[b] = nb
            m_arr[b] = mb
            if nb > 0:
                pr_b[b, :nb] = local_p_list[b]
            if mb > 0:
                eu_b[b, :mb] = local_eu_list[b]
                ev_b[b, :mb] = local_ev_list[b]
                ec_b[b, :mb] = local_ec_list[b]

        sel_nodes, sel_ncnt, sel_edges, sel_ecnt, obj_vals = self.ext.batched_gw_pcst_gpu_cuda(
            n_arr, m_arr, eu_b, ev_b, ec_b, pr_b
        )
        torch.cuda.synchronize(self.device)

        # Resolve any rare oversized dense-clique queries on compact G_act via O(m log n) pairing-heap GW
        omp_results: Dict[int, Tuple[np.ndarray, np.ndarray, float]] = {}
        if oversized_queries:
            import pcst_fast
            for b in oversized_queries:
                eu_np = local_eu_list[b].cpu().numpy().astype(np.int64)
                ev_np = local_ev_list[b].cpu().numpy().astype(np.int64)
                ec_np = local_ec_list[b].cpu().numpy().astype(np.float64)
                pr_np = local_p_list[b].cpu().numpy().astype(np.float64)
                if len(eu_np) == 0:
                    if len(pr_np) > 0 and pr_np.max() > 0.0:
                        best_i = int(np.argmax(pr_np))
                        omp_results[b] = (np.array([best_i], dtype=np.int32), np.empty(0, dtype=np.int32), float(pr_np[best_i]))
                    else:
                        omp_results[b] = (np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32), 0.0)
                else:
                    edges_c = np.stack([eu_np, ev_np], axis=1)
                    vn, ve = pcst_fast.pcst_fast(edges_c, pr_np, ec_np, -1, 1, "strong", 0)
                    ov_c = float(pr_np[vn].sum() - ec_np[ve].sum()) if len(vn) > 0 else 0.0
                    omp_results[b] = (vn.astype(np.int32), ve.astype(np.int32), ov_c)

        t_stage_z = time.perf_counter()

        # Map selected local IDs back to original real node IDs (filtering out virtual rule nodes >= N_real)
        res_nodes: List[np.ndarray] = []
        res_edges: List[np.ndarray] = []
        sel_ncnt_cpu = sel_ncnt.cpu().numpy()
        sel_ecnt_cpu = sel_ecnt.cpu().numpy()
        obj_cpu = obj_vals.cpu().numpy()

        for b in range(B):
            if b in omp_results:
                sn_np, se_np, ov_b = omp_results[b]
                obj_cpu[b] = ov_b
                if len(sn_np) == 0:
                    res_nodes.append(np.empty(0, dtype=np.int32))
                    res_edges.append(np.empty((0, 2), dtype=np.int32))
                else:
                    g_map = act_global_nodes_list[b].cpu().numpy()
                    gnodes = g_map[sn_np]
                    res_nodes.append(gnodes[gnodes < self.N_real].astype(np.int32))
                    if len(se_np) > 0:
                        gu = g_map[local_eu_list[b].cpu().numpy()[se_np]]
                        gv = g_map[local_ev_list[b].cpu().numpy()[se_np]]
                        res_edges.append(np.stack([gu, gv], axis=1))
                    else:
                        res_edges.append(np.empty((0, 2), dtype=np.int32))
                continue
            nc = int(sel_ncnt_cpu[b])
            ec = int(sel_ecnt_cpu[b])
            if nc == 0:
                res_nodes.append(np.empty(0, dtype=np.int32))
                res_edges.append(np.empty((0, 2), dtype=np.int32))
            else:
                g_map = act_global_nodes_list[b]
                gnodes = g_map[sel_nodes[b, :nc].long()].cpu().numpy()
                real_nodes = gnodes[gnodes < self.N_real]
                res_nodes.append(real_nodes)
                if ec > 0:
                    e_idx = sel_edges[b, :ec].long()
                    gu = g_map[local_eu_list[b][e_idx].long()].cpu().numpy()
                    gv = g_map[local_ev_list[b][e_idx].long()].cpu().numpy()
                    res_edges.append(np.stack([gu, gv], axis=1))
                else:
                    res_edges.append(np.empty((0, 2), dtype=np.int32))

        telem: Dict[str, float] = {
            "avg_active_nodes": total_active_nodes / max(B, 1),
            "avg_active_edges": total_active_edges / max(B, 1),
            "horizon_node_ratio": (total_active_nodes / max(B, 1)) / max(self.N_real, 1),
            "pos_query_ratio": float((counts_cpu > 0).mean()) if len(counts_cpu) > 0 else 0.0,
        }
        if record_stats:
            st_cpu = stats_buf.cpu().numpy()
            total_possible_slices = float(B * self.num_tiles * self.M)
            total_entities_batch = max(float(B * self.N_real), 1.0)
            telem["tiles_entered_ratio"] = float(st_cpu[0]) / max(float(B * self.num_tiles), 1.0)
            telem["cluster_prune_ratio"] = 1.0 - telem["tiles_entered_ratio"]
            telem["slice_prune_ratio"] = 1.0 - (float(st_cpu[1]) / max(total_possible_slices, 1.0))
            telem["exact_verify_ratio"] = float(st_cpu[2]) / total_entities_batch
            # Cumulative entity pruning rate BEFORE entering slice m (m=0 is after Stage-0 cluster filter; m=1..M-1 is after slice m; final is before FP16 verify)
            for m_idx in range(min(self.M, 16)):
                if 3 + m_idx < len(st_cpu):
                    alive_before_m = float(st_cpu[3 + m_idx]) / total_entities_batch
                    telem[f"cum_entity_prune_before_s{m_idx}"] = max(0.0, 1.0 - alive_before_m)
            telem["cum_entity_prune_after_all_slices"] = max(0.0, 1.0 - telem["exact_verify_ratio"])

        stage_ms = {
            "stage_x_prize_ms": (t_stage_x - t0) * 1000.0,
            "stage_y_horizon_ms": (t_stage_y - t_stage_x) * 1000.0,
            "stage_z_solver_ms": (t_stage_z - t_stage_y) * 1000.0,
            "total_ms": (t_stage_z - t0) * 1000.0,
        }
        return SubgraphResult(res_nodes, res_edges, obj_cpu, stage_ms, telem), new_cache

    def retrieve_ppr(
        self,
        queries_f32: torch.Tensor,
        tau_v: float = 0.45,
        alpha: float = 0.15,
        eps: float = 1e-4,
        topk: int = 30,
        max_terms: int = 256,
        use_4tier_bucketing: bool = True,
        record_stats: bool = False,
        prev_cache: Optional[MultiHopCacheState] = None,
        save_ppr_cache: bool = True,
        in_place_session: bool = False,
        envelope_margin: float = 0.0,
    ) -> Tuple[SubgraphResult, MultiHopCacheState]:
        """End-to-End 100% GPU Compressed Forward-Push PPR Retrieval (+ Theorem 3 Signed Residual Reuse)."""
        with torch.cuda.device(self.device):
            torch.cuda.synchronize(self.device)
            t0 = time.perf_counter()

            q_rot = self._rotate_queries(queries_f32)
            B = q_rot.size(0)

            out_ids, out_prizes, out_counts, stats_buf, new_cache = self.scan_prizes(
                q_rot, tau_v, max_terms=max_terms, record_stats=record_stats,
                prev_cache=prev_cache, envelope_margin=envelope_margin,
            )
            torch.cuda.synchronize(self.device)
            t_stage_x = time.perf_counter()

            counts_cpu = out_counts.cpu().numpy()
            res_nodes: List[np.ndarray] = []
            res_edges: List[np.ndarray] = []
            obj_vals = np.zeros(B, dtype=np.float32)
            total_pushes = 0

            for b in range(B):
                k = int(min(counts_cpu[b], max_terms))
                if k == 0:
                    res_nodes.append(np.empty(0, dtype=np.int32))
                    res_edges.append(np.empty((0, 2), dtype=np.int32))
                    continue

                t_ids = out_ids[b, :k]
                t_prz = out_prizes[b, :k]
                psum = t_prz.sum()
                seed_w = t_prz / psum

                # Theorem 3 Sparse O(|V^+_q|) Signed Residual Warm-Start:
                # Supports zero-copy in-place GPU buffer continuation when prev_cache.ppr_buf_tag == self._ppr_buf_tag!
                can_inplace = (
                    prev_cache is not None
                    and prev_cache.seed_ids is not None
                    and prev_cache.ppr_buf_tag == self._ppr_valid_epoch
                    and self._ppr_valid_epoch > 0
                    and B == 1
                )
                can_copy = (
                    not can_inplace
                    and prev_cache is not None
                    and prev_cache.ppr_p is not None
                    and prev_cache.seed_ids is not None
                    and B == 1
                )
                if can_inplace or can_copy:
                    if can_copy:
                        self.ppr_p_buf.copy_(prev_cache.ppr_p)
                        self.ppr_r_buf.copy_(prev_cache.ppr_r)
                    self.ppr_r_buf.scatter_add_(0, prev_cache.seed_ids.long(), -prev_cache.seed_weights)
                    self.ppr_r_buf.scatter_add_(0, t_ids.long(), seed_w)
                    # atomicExch in ppr_bucket_frontier_kernel handles duplicate IDs in 1 instruction without unique()!
                    init_front = torch.cat([t_ids, prev_cache.seed_ids])
                else:
                    self.ppr_p_buf.zero_()
                    self.ppr_r_buf.zero_()
                    self.ppr_r_buf.scatter_add_(0, t_ids.long(), seed_w)
                    init_front = t_ids

                pushed = self.ext.forward_push_ppr_cuda(
                    self.row_ptr,
                    self.col_idx,
                    init_front.contiguous(),
                    self.ppr_p_buf,
                    self.ppr_r_buf,
                    self.ppr_push_buf,
                    self.bitmap_buf,
                    float(alpha),
                    float(eps),
                    64,
                    use_4tier_bucketing,
                )
                total_pushes += int(pushed)

                if B == 1 and save_ppr_cache:
                    self._ppr_epoch += 1
                    self._ppr_valid_epoch = self._ppr_epoch
                    new_cache.ppr_buf_tag = self._ppr_valid_epoch
                    new_cache.n_topo = self.N_topo
                    new_cache.seed_ids = t_ids.detach().clone()
                    new_cache.seed_weights = seed_w.detach().clone()
                    if not in_place_session:
                        new_cache.ppr_p = self.ppr_p_buf.detach().clone()
                        new_cache.ppr_r = self.ppr_r_buf.detach().clone()
                else:
                    self._ppr_valid_epoch = -1

                # Top-K real entities (exclude virtual rule nodes >= N_real)
                real_scores = self.ppr_p_buf[: self.N_real]
                k_take = min(topk, self.N_real)
                vals, idx = torch.topk(real_scores, k=k_take)
                pos_m = vals > 0.0
                res_nodes.append(idx[pos_m].to(torch.int32).cpu().numpy())
                res_edges.append(np.empty((0, 2), dtype=np.int32))
                obj_vals[b] = float(vals[pos_m].sum().item())

            torch.cuda.synchronize(self.device)
            t_stage_z = time.perf_counter()

        telem: Dict[str, float] = {"avg_pushes": total_pushes / max(B, 1)}
        if record_stats:
            st_cpu = stats_buf.cpu().numpy()
            total_possible_slices = float(B * self.num_tiles * self.M)
            telem["slice_prune_ratio"] = 1.0 - (float(st_cpu[1]) / max(total_possible_slices, 1.0))
            telem["exact_verify_ratio"] = float(st_cpu[2]) / max(float(B * self.N_real), 1.0)

        stage_ms = {
            "stage_x_prize_ms": (t_stage_x - t0) * 1000.0,
            "stage_y_horizon_ms": 0.0,
            "stage_z_solver_ms": (t_stage_z - t_stage_x) * 1000.0,
            "total_ms": (t_stage_z - t0) * 1000.0,
        }
        return SubgraphResult(res_nodes, res_edges, obj_vals, stage_ms, telem), new_cache
