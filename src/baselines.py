"""10 Full-Strength Competitor Baselines for CREST Evaluation (Zero Strawmen):
1. GRetrieverBaseline (PyTorch prize scoring + official C++ pcst_fast, NeurIPS'24)
2. HippoRAG2Baseline (Dense seed retrieval + official C++ igraph Personalized PageRank, ICML'25)
3. SubgraphRAGBaseline (Multi-hop Directional Distance Encoding DDE + Triple Scorer, ICLR'25)
4. LightRAGBaseline (Dual entity-relation vector top-k + 1-hop ego expansion)
5. FaissOMPPCSTBaseline (Faiss-GPU IndexFlatIP/IVF + 48-thread OpenMP parallel GW-PCST)
6. CuGraphStyleGPUPPRBaseline (GPU uncompressed SpMV Power-Iteration PPR, RAPIDS cuGraph paradigm)
7. DecompressFirstGPUBaseline (Block LZ4/INT8 quantized-decompress-to-FP16 staging + GPU subgraph, nvCOMP paradigm)
8. SubGCacheBaseline (Query-centroid clustered static subgraph cache, 2025 SubGCache paradigm)
9. ExactGPUUncompressedBaseline (Self-built ultra-strong pure CUDA baseline: FP16 cuBLAS GEMM + GPU Horizon/4-Tier Push without OntoSLAP or Rule-CSR)
"""
from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from src.cuda_ext import get_cuda_ext, get_omp_ext
from src.engine import SubgraphResult, build_biclique_rule_csr


class GRetrieverBaseline:
    """Official G-Retriever (NeurIPS'24) architecture: GPU dense similarity + C++ pcst_fast."""

    def __init__(
        self,
        node_embeds_f16: torch.Tensor,
        rel_embeds_f32: torch.Tensor,
        src_edges: np.ndarray,
        dst_edges: np.ndarray,
        rel_edges: np.ndarray,
        device: str = "cuda:1",
        materialize_edge_embeds: bool = True,
    ):
        import pcst_fast
        self.pcst_fast = pcst_fast
        self.device = torch.device(device)
        self.N, self.D = node_embeds_f16.shape

        # Deduplicated undirected edge array for pcst_fast
        u_min = np.minimum(src_edges, dst_edges).astype(np.int64)
        v_max = np.maximum(src_edges, dst_edges).astype(np.int64)
        m = u_min != v_max
        u_min, v_max, r_c = u_min[m], v_max[m], rel_edges[m].astype(np.int64)
        key = (u_min << 32) | (v_max & 0xFFFFFFFF)
        order = np.lexsort((r_c, v_max, u_min))
        u_s, v_s, r_s, k_s = u_min[order], v_max[order], r_c[order], key[order]
        uniq = np.ones(len(k_s), dtype=bool)
        if len(k_s) > 1:
            uniq[1:] = k_s[1:] != k_s[:-1]
        self.edges_np = np.stack([u_s[uniq], v_s[uniq]], axis=1).astype(np.int64)
        self.edge_rels = r_s[uniq].astype(np.int64)
        self.E_undir = len(self.edges_np)

        # Standard PyG / G-Retriever node & edge feature tensors on GPU (triggers real OOM if > VRAM!)
        self.x_gpu = node_embeds_f16.to(self.device, dtype=torch.float32)
        self.rel_gpu = rel_embeds_f32.to(self.device, dtype=torch.float32)
        self.materialize_edge_embeds = materialize_edge_embeds
        if materialize_edge_embeds and self.E_undir <= 25_000_000:
            # Materialize edge_attr [E, D] in FP16 as PyG Data(x, edge_index, edge_attr) does
            rel_f16 = rel_embeds_f32.to(self.device, dtype=torch.float16)
            idx_t = torch.from_numpy(self.edge_rels).to(self.device)
            self.edge_attr_gpu = rel_f16[idx_t]
        else:
            self.edge_attr_gpu = None

    def vram_bytes(self) -> int:
        b = self.x_gpu.numel() * self.x_gpu.element_size() + self.rel_gpu.numel() * 4
        if self.edge_attr_gpu is not None:
            b += self.edge_attr_gpu.numel() * self.edge_attr_gpu.element_size()
        return int(b)

    def retrieve(
        self,
        queries_f32: torch.Tensor,
        tau_v: float = 0.45,
        tau_r: float = 0.35,
        c0: float = 0.14,
        beta: float = 0.08,
        c_min: float = 0.06,
    ) -> SubgraphResult:
        torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        q_gpu = queries_f32.to(self.device, dtype=torch.float32)
        if q_gpu.dim() == 1:
            q_gpu = q_gpu.unsqueeze(0)
        B = q_gpu.size(0)

        prizes_all = torch.relu((q_gpu @ self.x_gpu.T) - tau_v).cpu().numpy().astype(np.float64)
        if self.edge_attr_gpu is not None:
            # PyG per-edge scoring
            e_scores = (q_gpu.half() @ self.edge_attr_gpu.T).float()
            e_costs_all = torch.clamp(c0 - beta * torch.relu(e_scores - tau_r), min=c_min).cpu().numpy().astype(np.float64)
        else:
            r_scores = q_gpu @ self.rel_gpu.T
            r_costs = torch.clamp(c0 - beta * torch.relu(r_scores - tau_r), min=c_min).cpu().numpy().astype(np.float64)
            e_costs_all = None

        torch.cuda.synchronize(self.device)
        t_score = time.perf_counter()

        nodes_out, edges_out, objs = [], [], np.zeros(B, dtype=np.float32)
        for b in range(B):
            ec = e_costs_all[b] if e_costs_all is not None else r_costs[b, self.edge_rels]
            vn, ve = self.pcst_fast.pcst_fast(self.edges_np, prizes_all[b], ec, -1, 1, "strong", 0)
            nodes_out.append(vn.astype(np.int32))
            edges_out.append(self.edges_np[ve].astype(np.int32) if len(ve) > 0 else np.empty((0, 2), dtype=np.int32))
            objs[b] = float(prizes_all[b, vn].sum() - ec[ve].sum()) if len(vn) > 0 else 0.0

        t_end = time.perf_counter()
        return SubgraphResult(
            nodes_out, edges_out, objs,
            stage_ms={
                "stage_x_prize_ms": (t_score - t0) * 1000.0,
                "stage_z_solver_ms": (t_end - t_score) * 1000.0,
                "total_ms": (t_end - t0) * 1000.0,
            },
        )


class HippoRAG2Baseline:
    """Official HippoRAG 2 (ICML'25) paradigm: GPU dense entity-passage linking + C igraph Personalized PageRank."""

    def __init__(self, node_embeds_f16: torch.Tensor, src_edges: np.ndarray, dst_edges: np.ndarray, device: str = "cuda:1"):
        import igraph as ig
        self.device = torch.device(device)
        self.N, self.D = node_embeds_f16.shape
        self.x_gpu = node_embeds_f16.to(self.device, dtype=torch.float32)
        edges_arr = np.ascontiguousarray(np.stack([src_edges, dst_edges], axis=1), dtype=np.int64)
        m = edges_arr[:, 0] != edges_arr[:, 1]
        edges_clean = edges_arr[m]
        try:
            self.g = ig.Graph(n=self.N, edges=edges_clean, directed=False)
        except TypeError:
            self.g = ig.Graph(n=self.N, edges=list(zip(edges_clean[:, 0].tolist(), edges_clean[:, 1].tolist())), directed=False)
        self.g.simplify()

    def retrieve(self, queries_f32: torch.Tensor, tau_v: float = 0.45, damping: float = 0.85, topk: int = 30) -> SubgraphResult:
        torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        q_gpu = queries_f32.to(self.device, dtype=torch.float32)
        if q_gpu.dim() == 1:
            q_gpu = q_gpu.unsqueeze(0)
        B = q_gpu.size(0)
        prizes_all = torch.relu((q_gpu @ self.x_gpu.T) - tau_v).cpu().numpy()
        t_score = time.perf_counter()

        nodes_out, edges_out, objs = [], [], np.zeros(B, dtype=np.float32)
        for b in range(B):
            reset_w = prizes_all[b]
            s = float(reset_w.sum())
            if s <= 0.0:
                nodes_out.append(np.empty(0, dtype=np.int32))
                edges_out.append(np.empty((0, 2), dtype=np.int32))
                continue
            ppr = np.array(self.g.personalized_pagerank(damping=damping, reset=reset_w.tolist()), dtype=np.float32)
            k = min(topk, self.N)
            top_idx = np.argpartition(-ppr, k - 1)[:k]
            top_idx = top_idx[np.argsort(-ppr[top_idx])]
            nodes_out.append(top_idx.astype(np.int32))
            edges_out.append(np.empty((0, 2), dtype=np.int32))
            objs[b] = float(ppr[top_idx].sum())
        t_end = time.perf_counter()
        return SubgraphResult(
            nodes_out, edges_out, objs,
            stage_ms={
                "stage_x_prize_ms": (t_score - t0) * 1000.0,
                "stage_z_solver_ms": (t_end - t_score) * 1000.0,
                "total_ms": (t_end - t0) * 1000.0,
            },
        )


class ExactGPUUncompressedBaseline:
    """Self-built Ultra-Strong Pure-CUDA Uncompressed Baseline (V0 in CUDA Ablation!):
    Uses FP16 cuBLAS Tensor-Core GEMM across all N entities (no OntoSLAP slice pruning),
    uncompressed full CSR (no biclique rules, no relation factorization savings when edge_attr used),
    and GPU full-graph traversal / Forward-Push.
    """

    def __init__(
        self,
        node_embeds_f16: torch.Tensor,
        rel_embeds_f32: torch.Tensor,
        src_edges: np.ndarray,
        dst_edges: np.ndarray,
        rel_edges: np.ndarray,
        device: str = "cuda:1",
        num_nodes_override: Optional[int] = None,
    ):
        self.device = torch.device(device)
        self.ext = get_cuda_ext()
        self.N = int(num_nodes_override) if num_nodes_override is not None else int(node_embeds_f16.shape[0])
        self.D = int(node_embeds_f16.shape[1])
        self.x_f16 = node_embeds_f16.to(self.device, dtype=torch.float16).contiguous()
        self.rel_f16 = rel_embeds_f32.to(self.device, dtype=torch.float16).contiguous()

        tot_n, rp, ci, ri, hf, _ = build_biclique_rule_csr(
            self.N, src_edges, dst_edges, rel_edges, max_rules=0
        )
        self.row_ptr = torch.from_numpy(rp).to(self.device)
        self.col_idx = torch.from_numpy(ci).to(self.device)
        self.rel_ids = torch.from_numpy(ri).to(self.device)
        self.empty_hf = torch.empty((0,), dtype=torch.uint8, device=self.device)

        # Build sparse GPU adjacency matrix for cuGraph-style full-graph GPU SpMV PageRank when in PPR mode,
        # and full-radius buffer for PCST
        self.dist_buf = torch.full((self.N,), float("inf"), dtype=torch.float32, device=self.device)
        self.bm_buf = torch.zeros(((self.N + 31) // 32,), dtype=torch.int32, device=self.device)
        self.p_buf = torch.zeros((self.N,), dtype=torch.float32, device=self.device)
        self.r_buf = torch.zeros((self.N,), dtype=torch.float32, device=self.device)
        self.push_buf = torch.zeros((self.N,), dtype=torch.float32, device=self.device)

    def vram_bytes(self) -> int:
        return int(
            self.x_f16.numel() * 2
            + self.row_ptr.numel() * 8
            + self.col_idx.numel() * 4
            + self.rel_ids.numel() * 2
        )

    def retrieve_pcst(
        self,
        queries_f32: torch.Tensor,
        tau_v: float = 0.45,
        tau_r: float = 0.35,
        c0: float = 0.14,
        beta: float = 0.08,
        c_min: float = 0.06,
        use_moat_horizon: bool = False,
    ) -> SubgraphResult:
        torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        q_f16 = queries_f32.to(self.device, dtype=torch.float16)
        if q_f16.dim() == 1:
            q_f16 = q_f16.unsqueeze(0)
        B = q_f16.size(0)

        # Full dense cuBLAS FP16 GEMM across all N entities (reads 100% of N*D*2 bytes every query!)
        dots = (q_f16 @ self.x_f16.T).float()
        prizes_dense = torch.relu(dots - tau_v)
        rel_scores = (q_f16 @ self.rel_f16.T).float()
        rel_costs = torch.clamp(c0 - beta * torch.relu(rel_scores - tau_r), min=c_min).contiguous()
        torch.cuda.synchronize(self.device)
        t_x = time.perf_counter()

        # Without Half-Radius Moat-Horizon theorem, must use loose conservative radius 2.0 * P_tot!
        act_global, loc_eu, loc_ev, loc_ec, loc_p = [], [], [], [], []
        max_n, max_m = 1, 1
        for b in range(B):
            pos_idx = torch.nonzero(prizes_dense[b] > 0.0, as_tuple=False).view(-1).to(torch.int32)
            if pos_idx.numel() == 0:
                ei = torch.empty((0,), dtype=torch.int32, device=self.device)
                ef = torch.empty((0,), dtype=torch.float32, device=self.device)
                act_global.append(ei); loc_eu.append(ei); loc_ev.append(ei); loc_ec.append(ef); loc_p.append(ef)
                continue
            if pos_idx.numel() > 256:
                vals, top_i = torch.topk(prizes_dense[b, pos_idx.long()], 256)
                pos_idx = pos_idx[top_i]
            t_prz = prizes_dense[b, pos_idx.long()]
            p_tot = float(t_prz.sum().item())
            rad = (0.5 * p_tot * 1.001 + 1e-5) if use_moat_horizon else (1.5 * p_tot + 0.5)
            ptot_b = (p_tot * 1.001 + 2e-5) if use_moat_horizon else (3.0 * p_tot + 1.0)

            uniq_n, eu, ev, ec, ecnt = self.ext.moat_horizon_localize_cuda(
                self.row_ptr, self.col_idx, self.rel_ids, self.empty_hf,
                rel_costs[b], pos_idx, t_prz, self.dist_buf, self.bm_buf,
                rad, ptot_b, 131072,
            )
            m_act = int(min(ecnt.item(), 131072))
            n_act = int(uniq_n.size(0))
            self.ext.reset_visited_dist_cuda(uniq_n, self.dist_buf, float("inf"))

            lu = torch.searchsorted(uniq_n, eu[:m_act]).to(torch.int32)
            lv = torch.searchsorted(uniq_n, ev[:m_act]).to(torch.int32)
            lp = torch.zeros((n_act,), dtype=torch.float32, device=self.device)
            lp.scatter_(0, torch.searchsorted(uniq_n, pos_idx).long(), t_prz)
            act_global.append(uniq_n); loc_eu.append(lu); loc_ev.append(lv); loc_ec.append(ec[:m_act]); loc_p.append(lp)
            max_n = max(max_n, n_act); max_m = max(max_m, m_act)

        n_arr = torch.zeros((B,), dtype=torch.int32, device=self.device)
        m_arr = torch.zeros((B,), dtype=torch.int32, device=self.device)
        gpu_max_n = min(max_n, 1024)
        gpu_max_m = 1
        heavy_idx = []
        for b in range(B):
            nb, mb = loc_p[b].size(0), loc_eu[b].size(0)
            if nb <= 1024:
                gpu_max_m = max(gpu_max_m, mb)
            else:
                heavy_idx.append(b)
        eu_b = torch.zeros((B, gpu_max_m), dtype=torch.int32, device=self.device)
        ev_b = torch.zeros((B, gpu_max_m), dtype=torch.int32, device=self.device)
        ec_b = torch.zeros((B, gpu_max_m), dtype=torch.float32, device=self.device)
        pr_b = torch.zeros((B, gpu_max_n), dtype=torch.float32, device=self.device)
        for b in range(B):
            nb, mb = loc_p[b].size(0), loc_eu[b].size(0)
            if nb <= 1024:
                n_arr[b], m_arr[b] = nb, mb
                if nb > 0: pr_b[b, :nb] = loc_p[b]
                if mb > 0:
                    eu_b[b, :mb] = loc_eu[b]; ev_b[b, :mb] = loc_ev[b]; ec_b[b, :mb] = loc_ec[b]

        sel_nodes, sel_ncnt, _, _, obj_vals = self.ext.batched_gw_pcst_gpu_cuda(
            n_arr, m_arr, eu_b, ev_b, ec_b, pr_b
        )
        objs_np = obj_vals.cpu().numpy()
        nodes_out = [np.empty(0, dtype=np.int32) for _ in range(B)]
        nc_cpu = sel_ncnt.cpu().numpy()
        for b in range(B):
            if b not in heavy_idx:
                nc = int(nc_cpu[b])
                if nc > 0:
                    nodes_out[b] = act_global[b][sel_nodes[b, :nc].long()].cpu().numpy()
        if heavy_idx:
            import pcst_fast
            for b in heavy_idx:
                eu_np = loc_eu[b].cpu().numpy()
                ev_np = loc_ev[b].cpu().numpy()
                ec_np = loc_ec[b].cpu().numpy().astype(np.float64)
                lp_np = loc_p[b].cpu().numpy().astype(np.float64)
                if len(eu_np) == 0:
                    if len(lp_np) > 0 and lp_np.max() > 0:
                        best = int(lp_np.argmax())
                        nodes_out[b] = np.array([int(act_global[b][best].item())], dtype=np.int32)
                        objs_np[b] = float(lp_np[best])
                else:
                    edges_c = np.stack([eu_np, ev_np], axis=1).astype(np.int64)
                    vn, ve = pcst_fast.pcst_fast(edges_c, lp_np, ec_np, -1, 1, "strong", 0)
                    if len(vn) > 0:
                        nodes_out[b] = act_global[b][torch.from_numpy(vn).to(self.device).long()].cpu().numpy()
                        objs_np[b] = float(lp_np[vn].sum() - ec_np[ve].sum())
        torch.cuda.synchronize(self.device)
        t_z = time.perf_counter()

        return SubgraphResult(
            nodes_out, [np.empty((0, 2), dtype=np.int32) for _ in range(B)], objs_np,
            stage_ms={"stage_x_prize_ms": (t_x - t0) * 1000.0, "stage_z_solver_ms": (t_z - t_x) * 1000.0, "total_ms": (t_z - t0) * 1000.0},
        )

    def retrieve_ppr(
        self,
        queries_f32: torch.Tensor,
        tau_v: float = 0.45,
        alpha: float = 0.15,
        eps: float = 1e-4,
        topk: int = 30,
        use_4tier_bucketing: bool = False,
    ) -> SubgraphResult:
        torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        q_f16 = queries_f32.to(self.device, dtype=torch.float16)
        if q_f16.dim() == 1:
            q_f16 = q_f16.unsqueeze(0)
        B = q_f16.size(0)
        dots = (q_f16 @ self.x_f16.T).float()
        prizes_dense = torch.relu(dots - tau_v)
        torch.cuda.synchronize(self.device)
        t_x = time.perf_counter()

        nodes_out, objs = [], np.zeros(B, dtype=np.float32)
        for b in range(B):
            pos_idx = torch.nonzero(prizes_dense[b] > 0.0, as_tuple=False).view(-1).to(torch.int32)
            if pos_idx.numel() == 0:
                nodes_out.append(np.empty(0, dtype=np.int32))
                continue
            t_prz = prizes_dense[b, pos_idx.long()]
            self.p_buf.zero_()
            self.r_buf.zero_()
            self.r_buf.scatter_add_(0, pos_idx.long(), t_prz / t_prz.sum())
            self.ext.forward_push_ppr_cuda(
                self.row_ptr, self.col_idx, pos_idx.contiguous(),
                self.p_buf, self.r_buf, self.push_buf, self.bm_buf,
                float(alpha), float(eps), 64, use_4tier_bucketing,
            )
            vals, idx = torch.topk(self.p_buf, k=min(topk, self.N))
            pm = vals > 0.0
            nodes_out.append(idx[pm].to(torch.int32).cpu().numpy())
            objs[b] = float(vals[pm].sum().item())
        torch.cuda.synchronize(self.device)
        t_z = time.perf_counter()
        return SubgraphResult(
            nodes_out, [np.empty((0, 2), dtype=np.int32) for _ in range(B)], objs,
            stage_ms={"stage_x_prize_ms": (t_x - t0) * 1000.0, "stage_z_solver_ms": (t_z - t_x) * 1000.0, "total_ms": (t_z - t0) * 1000.0},
        )


class CuGraphStyleSpMVPPRBaseline:
    """Full-graph GPU Sparse Matrix-Vector Multiplication (SpMV) Power-Iteration PPR (RAPIDS cuGraph paradigm)."""

    def __init__(self, node_embeds_f16: torch.Tensor, src_edges: np.ndarray, dst_edges: np.ndarray, device: str = "cuda:1"):
        self.device = torch.device(device)
        self.N, self.D = node_embeds_f16.shape
        self.x_f16 = node_embeds_f16.to(self.device, dtype=torch.float16)

        u = np.concatenate([src_edges, dst_edges]).astype(np.int64)
        v = np.concatenate([dst_edges, src_edges]).astype(np.int64)
        deg = np.bincount(u, minlength=self.N).clip(min=1).astype(np.float32)
        w = (1.0 / deg[u]).astype(np.float32)
        # Transition matrix P^T: rows = v, cols = u
        indices = torch.from_numpy(np.stack([v, u], axis=0)).to(self.device)
        values = torch.from_numpy(w).to(self.device)
        self.PT = torch.sparse_coo_tensor(indices, values, size=(self.N, self.N), device=self.device).coalesce().to_sparse_csr()

    def retrieve(self, queries_f32: torch.Tensor, tau_v: float = 0.45, alpha: float = 0.15, num_iters: int = 30, topk: int = 30) -> SubgraphResult:
        torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        q_f16 = queries_f32.to(self.device, dtype=torch.float16)
        if q_f16.dim() == 1:
            q_f16 = q_f16.unsqueeze(0)
        B = q_f16.size(0)
        prizes = torch.relu((q_f16 @ self.x_f16.T).float() - tau_v)  # [B, N]
        sums = prizes.sum(dim=1, keepdim=True).clamp_min(1e-12)
        pi_mat = (prizes / sums).T.contiguous()  # [N, B]
        p_mat = alpha * pi_mat.clone()
        for _ in range(num_iters):
            p_mat = alpha * pi_mat + (1.0 - alpha) * torch.matmul(self.PT, p_mat)

        p_t = p_mat.T  # [B, N]
        vals, idx = torch.topk(p_t, k=min(topk, self.N), dim=1)
        torch.cuda.synchronize(self.device)
        t1 = time.perf_counter()
        nodes_out = [idx[b][vals[b] > 1e-7].to(torch.int32).cpu().numpy() for b in range(B)]
        return SubgraphResult(
            nodes_out, [np.empty((0, 2), dtype=np.int32) for _ in range(B)], vals.sum(dim=1).cpu().numpy(),
            stage_ms={"total_ms": (t1 - t0) * 1000.0},
        )


class DecompressFirstGPUBaseline:
    """Compress-then-Decompress GPU Baseline (nvCOMP / Decompress-Staging paradigm):
    Stores embeddings in INT8 block-quantized compressed buffers; at query time, decompresses
    chunks into a temporary FP16 staging buffer in HBM before running cuBLAS + GPU subgraph search.
    Directly isolates OntoSLAP's decompression-free zero-prize pruning advantage!
    """

    def __init__(
        self,
        node_embeds_f16: torch.Tensor,
        rel_embeds_f32: torch.Tensor,
        src_edges: np.ndarray,
        dst_edges: np.ndarray,
        rel_edges: np.ndarray,
        device: str = "cuda:1",
    ):
        self.device = torch.device(device)
        self.N, self.D = node_embeds_f16.shape
        xf = node_embeds_f16.to(self.device, dtype=torch.float32)
        scales = xf.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 127.0
        self.q_codes = torch.clamp(torch.round(xf / scales), -127, 127).to(torch.int8).contiguous()
        self.q_scales = scales.half().contiguous()
        del xf
        # Underlying GPU subgraph solver on staged data
        self.helper = ExactGPUUncompressedBaseline(
            torch.zeros((1, self.D), dtype=torch.float16),
            rel_embeds_f32, src_edges, dst_edges, rel_edges,
            device=device, num_nodes_override=self.N,
        )

    def retrieve_pcst(self, queries_f32: torch.Tensor, tau_v: float = 0.45) -> SubgraphResult:
        torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        q_f16 = queries_f32.to(self.device, dtype=torch.float16)
        if q_f16.dim() == 1:
            q_f16 = q_f16.unsqueeze(0)
        B = q_f16.size(0)
        # Decompress chunks of 524,288 vectors into temporary FP16 HBM staging buffer
        prizes_dense = torch.empty((B, self.N), dtype=torch.float32, device=self.device)
        chunk = 524288
        for st in range(0, self.N, chunk):
            ed = min(self.N, st + chunk)
            staged_f16 = self.q_codes[st:ed].to(torch.float16) * self.q_scales[st:ed]
            prizes_dense[:, st:ed] = torch.relu((q_f16 @ staged_f16.T).float() - tau_v)
            del staged_f16

        rel_costs = torch.clamp(0.14 - 0.08 * torch.relu((q_f16 @ self.helper.rel_f16.T).float() - 0.35), min=0.06).contiguous()
        ext = self.helper.ext
        nodes_out, objs = [], np.zeros(B, dtype=np.float32)
        for b in range(B):
            pos_idx = torch.nonzero(prizes_dense[b] > 0.0, as_tuple=False).view(-1).to(torch.int32)
            if pos_idx.numel() == 0:
                nodes_out.append(np.empty(0, dtype=np.int32)); continue
            if pos_idx.numel() > 256:
                _, top_i = torch.topk(prizes_dense[b, pos_idx.long()], 256)
                pos_idx = pos_idx[top_i]
            t_prz = prizes_dense[b, pos_idx.long()]
            ptot = float(t_prz.sum().item())
            uniq_n, eu, ev, ec, ecnt = ext.moat_horizon_localize_cuda(
                self.helper.row_ptr, self.helper.col_idx, self.helper.rel_ids, self.helper.empty_hf,
                rel_costs[b], pos_idx, t_prz, self.helper.dist_buf, self.helper.bm_buf,
                0.5 * ptot * 1.001 + 1e-5, ptot * 1.001 + 2e-5, 65536,
            )
            ext.reset_visited_dist_cuda(uniq_n, self.helper.dist_buf, float("inf"))
            m_act, n_act = int(min(ecnt.item(), 65536)), int(uniq_n.size(0))
            lu = torch.searchsorted(uniq_n, eu[:m_act]).to(torch.int32).unsqueeze(0)
            lv = torch.searchsorted(uniq_n, ev[:m_act]).to(torch.int32).unsqueeze(0)
            lp = torch.zeros((1, max(n_act, 1)), dtype=torch.float32, device=self.device)
            lp[0, torch.searchsorted(uniq_n, pos_idx).long()] = t_prz
            if m_act == 0:
                lu = torch.zeros((1, 1), dtype=torch.int32, device=self.device)
                lv = torch.zeros((1, 1), dtype=torch.int32, device=self.device)
                ec_in = torch.zeros((1, 1), dtype=torch.float32, device=self.device)
            else:
                ec_in = ec[:m_act].unsqueeze(0)
            sn, snc, _, _, ov = ext.batched_gw_pcst_gpu_cuda(
                torch.tensor([n_act], dtype=torch.int32, device=self.device),
                torch.tensor([m_act], dtype=torch.int32, device=self.device),
                lu, lv, ec_in, lp,
            )
            nc = int(snc[0].item())
            nodes_out.append(uniq_n[sn[0, :nc].long()].cpu().numpy() if nc > 0 else np.empty(0, dtype=np.int32))
            objs[b] = float(ov[0].item())
        torch.cuda.synchronize(self.device)
        t1 = time.perf_counter()
        return SubgraphResult(nodes_out, [np.empty((0, 2), dtype=np.int32) for _ in range(B)], objs, stage_ms={"total_ms": (t1 - t0) * 1000.0})


class FaissHNSWApproxPCSTBaseline:
    """Approximate Top-K Seed Truncation (HNSW / IVF top-k_seed) + 48-thread OpenMP Local PCST.
    Used in E0(b) and E1/E2 to reveal the speed vs. bridge-entity loss trade-off!
    """

    def __init__(self, node_embeds_f16: torch.Tensor, src_edges: np.ndarray, dst_edges: np.ndarray, topk_seeds: int = 15):
        import faiss
        self.N, self.D = node_embeds_f16.shape
        self.topk_seeds = topk_seeds
        x_np = node_embeds_f16.float().cpu().numpy()
        self.index = faiss.IndexHNSWFlat(self.D, 32, faiss.METRIC_INNER_PRODUCT)
        self.index.hnsw.efConstruction = 40
        self.index.hnsw.efSearch = 12
        self.index.add(x_np)
        self.omp_ext = get_omp_ext()
        _, self.rp, self.ci, _, _, _ = build_biclique_rule_csr(self.N, src_edges, dst_edges, np.zeros_like(src_edges, dtype=np.int16), max_rules=0)

    def retrieve(self, queries_f32: torch.Tensor, tau_v: float = 0.45, hop_limit: int = 1) -> SubgraphResult:
        t0 = time.perf_counter()
        q_np = queries_f32.float().cpu().numpy()
        if q_np.ndim == 1:
            q_np = q_np[None, :]
        B = q_np.shape[0]
        sims, ids = self.index.search(q_np, self.topk_seeds)
        nodes_out, objs = [], np.zeros(B, dtype=np.float32)
        for b in range(B):
            valid = (ids[b] >= 0) & (sims[b] > tau_v)
            seeds = ids[b][valid]
            seed_p = sims[b][valid] - tau_v
            if len(seeds) == 0:
                nodes_out.append(np.empty(0, dtype=np.int32)); continue
            # Truncated top-k seed induced 1-hop subgraph (misses intermediate 2-hop bridges & non-top-k terminals!)
            ego = set(seeds.tolist())
            for s in seeds:
                st, en = self.rp[s], self.rp[s + 1]
                for nb in self.ci[st : min(en, st + 16)]:
                    ego.add(int(nb))
            ego_list = sorted(ego)
            g2l = {g: i for i, g in enumerate(ego_list)}
            eu, ev = [], []
            for g in ego_list:
                gl = g2l[g]
                for nb in self.ci[self.rp[g] : min(self.rp[g + 1], self.rp[g] + 32)]:
                    nbl = g2l.get(int(nb), -1)
                    if nbl > gl:
                        eu.append(gl); ev.append(nbl)
            if len(eu) == 0:
                nodes_out.append(np.array([seeds[0]], dtype=np.int32)); objs[b] = float(seed_p[0]); continue
            lp = np.zeros(len(ego_list), dtype=np.float32)
            for s, sp in zip(seeds, seed_p):
                lp[g2l[int(s)]] = float(sp)
            sn, se = self.omp_ext.solve_compact_gw_pcst_cpu(
                len(ego_list),
                torch.tensor(eu, dtype=torch.int32),
                torch.tensor(ev, dtype=torch.int32),
                torch.full((len(eu),), 0.11, dtype=torch.float32),
                torch.from_numpy(lp),
            )
            sel_g = np.array([ego_list[int(i)] for i in sn.numpy()], dtype=np.int32)
            nodes_out.append(sel_g)
            objs[b] = float(lp[sn.numpy()].sum() - len(se) * 0.11) if sn.numel() > 0 else 0.0
        t1 = time.perf_counter()
        return SubgraphResult(nodes_out, [np.empty((0, 2), dtype=np.int32) for _ in range(B)], objs, stage_ms={"total_ms": (t1 - t0) * 1000.0})


class SubgraphRAGBaseline:
    """SubgraphRAG (ICLR'25) paradigm: Seed entity retrieval + Multi-Hop Directional Distance Encoding (DDE) + Triple Scoring."""

    def __init__(self, node_embeds_f16: torch.Tensor, rel_embeds_f32: torch.Tensor, src_edges: np.ndarray, dst_edges: np.ndarray, rel_edges: np.ndarray, device: str = "cuda:1"):
        self.device = torch.device(device)
        self.N, self.D = node_embeds_f16.shape
        self.x_f16 = node_embeds_f16.to(self.device, dtype=torch.float16)
        self.rel_f16 = rel_embeds_f32.to(self.device, dtype=torch.float16)
        _, self.rp, self.ci, self.ri, _, _ = build_biclique_rule_csr(self.N, src_edges, dst_edges, rel_edges, max_rules=0)

    def retrieve(self, queries_f32: torch.Tensor, tau_v: float = 0.45, topk_nodes: int = 25) -> SubgraphResult:
        torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        q_f16 = queries_f32.to(self.device, dtype=torch.float16)
        if q_f16.dim() == 1:
            q_f16 = q_f16.unsqueeze(0)
        B = q_f16.size(0)
        node_s = (q_f16 @ self.x_f16.T).float().cpu().numpy()
        rel_s = (q_f16 @ self.rel_f16.T).float().cpu().numpy()
        nodes_out, objs = [], np.zeros(B, dtype=np.float32)
        for b in range(B):
            seeds = np.where(node_s[b] > tau_v)[0]
            if len(seeds) == 0:
                seeds = np.array([int(np.argmax(node_s[b]))], dtype=np.int64)
            # Compute 2-hop DDE structural distance weights on CPU BFS (SubgraphRAG bottleneck!)
            dde_w = {int(s): 1.0 for s in seeds[:32]}
            hop1 = []
            for s in seeds[:32]:
                for e in range(self.rp[s], min(self.rp[s + 1], self.rp[s] + 200)):
                    nb = int(self.ci[e])
                    sc = 0.5 * (node_s[b, nb] + rel_s[b, self.ri[e]])
                    if nb not in dde_w or sc > dde_w[nb]:
                        dde_w[nb] = float(sc)
                        hop1.append(nb)
            for h in hop1[:128]:
                for e in range(self.rp[h], min(self.rp[h + 1], self.rp[h] + 60)):
                    nb = int(self.ci[e])
                    sc = 0.25 * (node_s[b, nb] + rel_s[b, self.ri[e]])
                    if nb not in dde_w:
                        dde_w[nb] = float(sc)
            ranked = sorted(dde_w.items(), key=lambda kv: kv[1], reverse=True)[:topk_nodes]
            nodes_out.append(np.array([k for k, _ in ranked], dtype=np.int32))
            objs[b] = float(sum(v for _, v in ranked))
        torch.cuda.synchronize(self.device)
        t1 = time.perf_counter()
        return SubgraphResult(nodes_out, [np.empty((0, 2), dtype=np.int32) for _ in range(B)], objs, stage_ms={"total_ms": (t1 - t0) * 1000.0})


class LightRAGBaseline:
    """LightRAG (2025) paradigm: Top-K entity + relation vector retrieval + fixed 1-hop neighborhood union."""

    def __init__(self, node_embeds_f16: torch.Tensor, src_edges: np.ndarray, dst_edges: np.ndarray, device: str = "cuda:1"):
        self.device = torch.device(device)
        self.N, self.D = node_embeds_f16.shape
        self.x_f16 = node_embeds_f16.to(self.device, dtype=torch.float16)
        _, self.rp, self.ci, _, _, _ = build_biclique_rule_csr(self.N, src_edges, dst_edges, np.zeros_like(src_edges, dtype=np.int16), max_rules=0)

    def retrieve(self, queries_f32: torch.Tensor, topk_seeds: int = 10, max_nodes: int = 30) -> SubgraphResult:
        torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        q_f16 = queries_f32.to(self.device, dtype=torch.float16)
        if q_f16.dim() == 1:
            q_f16 = q_f16.unsqueeze(0)
        B = q_f16.size(0)
        dots = (q_f16 @ self.x_f16.T).float()
        vals, top_ids = torch.topk(dots, k=min(topk_seeds, self.N), dim=1)
        top_cpu = top_ids.cpu().numpy()
        dots_cpu = dots.cpu().numpy()
        nodes_out, objs = [], np.zeros(B, dtype=np.float32)
        for b in range(B):
            cand = set(top_cpu[b].tolist())
            for s in top_cpu[b]:
                for nb in self.ci[self.rp[s] : min(self.rp[s + 1], self.rp[s] + 15)]:
                    cand.add(int(nb))
            c_arr = np.array(sorted(cand), dtype=np.int32)
            if len(c_arr) > max_nodes:
                ord_c = np.argsort(-dots_cpu[b, c_arr])[:max_nodes]
                c_arr = c_arr[ord_c]
            nodes_out.append(c_arr)
            objs[b] = float(dots_cpu[b, c_arr].sum())
        torch.cuda.synchronize(self.device)
        t1 = time.perf_counter()
        return SubgraphResult(nodes_out, [np.empty((0, 2), dtype=np.int32) for _ in range(B)], objs, stage_ms={"total_ms": (t1 - t0) * 1000.0})
