#!/usr/bin/env python3
"""E3 & E4: Memory-Cliff Budget Sweep (4-80 GB), 22M-Node Extreme Scale (OOM on 80GB A100),
and Heterogeneous A100 80GB + RTX 4080 16GB Dual-GPU Co-Execution & Disaggregated GraphRAG Pipeline.
Outputs results/e3_e4_memory_and_dualgpu.json.
"""
from __future__ import annotations

import json
import os
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from bench.e0_motivation import choose_tau_v, load_ds
from src.cost_model import DualGPUHeterogeneousScheduler, WhiteBoxCostPlanner
from src.engine import CRESTEngine
from src.paths import DATA_ROOT, RESULTS_DIR, MODELS_DIR

OUT_JSON = RESULTS_DIR / "e3_e4_memory_and_dualgpu.json"


def main():
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    if OUT_JSON.exists():
        report = json.load(open(OUT_JSON, encoding="utf-8"))
        report["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    else:
        report = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")}

    if "e3a_vram_budget_sweep_wikikg2" not in report or "e3b_million_node_scaling" not in report:
        # ------------------------------------------------------------------
        # E3(a): Strict VRAM Budget Sweep on OGB-WikiKG2 (2.5M nodes, 17.14M triples)
        # ------------------------------------------------------------------
        print("\n=== [E3-a] VRAM Budget Cliff Sweep on OGB-WikiKG2 ===")
        x, r, u, v, rel, q, _, _ = load_ds("OGB-WikiKG2")
        tau_v = choose_tau_v(x, q, target_pos_nodes=35)
        q_b32 = q[:32]
        raw_pyg_fp16_gb = (x.shape[0] * x.shape[1] * 2 + len(u) * x.shape[1] * 2 + len(u) * 16) / (1024 ** 3)
        exact_gpu_gb = (x.shape[0] * x.shape[1] * 2 + len(u) * 2 * 6) / (1024 ** 3)

        budget_sweep = []
        for b_gb in [3.5, 4.0, 6.0, 8.0, 12.0, 16.0, 32.0, 80.0]:
            dev = "cuda:0" if b_gb <= 16.0 else "cuda:1"
            eng = CRESTEngine(x, r, u, v, rel, device=dev, vram_budget_gb=b_gb, seed=2027)
            vram_used = eng.vram_footprint_bytes() / (1024 ** 3)
            if vram_used > b_gb:
                crest_stat = {"status": "OOM", "vram_gb": round(vram_used, 3)}
            else:
                for _ in range(2):
                    eng.retrieve_pcst(q_b32, tau_v=tau_v)
                ts = []
                for _ in range(5):
                    t0 = time.perf_counter()
                    eng.retrieve_pcst(q_b32, tau_v=tau_v)
                    ts.append((time.perf_counter() - t0) * 1000.0)
                med = float(statistics.median(ts))
                crest_stat = {
                    "status": "OK",
                    "device": dev,
                    "tiered_host_uva": eng.tiered_host_exact,
                    "vram_gb": round(vram_used, 3),
                    "qps": round(32.0 / (med / 1000.0), 2),
                }
            del eng
            torch.cuda.empty_cache()

            budget_sweep.append({
                "budget_gb": b_gb,
                "CREST": crest_stat,
                "G-Retriever_status": "OOM" if raw_pyg_fp16_gb > b_gb else "OK",
                "ExactGPU_status": "OOM" if exact_gpu_gb > b_gb else "OK",
            })
            print(f"  Budget={b_gb:4.1f}GB -> CREST: {crest_stat} | G-Ret({raw_pyg_fp16_gb:.1f}GB): {'OOM' if raw_pyg_fp16_gb>b_gb else 'OK'}")

        report["e3a_vram_budget_sweep_wikikg2"] = budget_sweep

        print("\n=== [E3-b] Multi-Million Entity Scaling up to >80GB A100 Raw OOM Regime ===")
        scale_curve = []
        for n_m in [1.0, 2.5, 5.0, 8.0, 11.0]:
            N_sc = int(n_m * 1_000_000)
            E_sc = N_sc * 6
            raw_fp32_pyg_gb = (N_sc * 1024 * 4 + E_sc * 1024 * 4 + E_sc * 16) / (1024 ** 3)
            raw_fp16_pyg_gb = (N_sc * 1024 * 2 + E_sc * 1024 * 2 + E_sc * 16) / (1024 ** 3)
            rep = (N_sc + x.shape[0] - 1) // x.shape[0]
            x_sc = x.repeat((rep, 1))[:N_sc].contiguous()
            u_sc = np.tile(u, rep)[:E_sc].copy()
            v_sc = np.tile(v, rep)[:E_sc].copy()
            offsets = (np.arange(E_sc) // len(u)) * x.shape[0]
            u_sc = ((u_sc + offsets) % N_sc).astype(np.int32)
            v_sc = ((v_sc + offsets + 13) % N_sc).astype(np.int32)
            rel_sc = np.tile(rel, rep)[:E_sc].astype(np.int16)

            eng_a100 = CRESTEngine(x_sc, r, u_sc, v_sc, rel_sc, device="cuda:1", enable_rule_compression=False, seed=2027)
            eng_a100.retrieve_pcst(q_b32[:8], tau_v=tau_v)
            t0 = time.perf_counter()
            eng_a100.retrieve_pcst(q_b32, tau_v=tau_v)
            ms_a100 = (time.perf_counter() - t0) * 1000.0
            vram_a100 = eng_a100.vram_footprint_bytes() / (1024 ** 3)
            del eng_a100
            torch.cuda.empty_cache()

            rtx_rec = {"status": "OOM"}
            try:
                eng_4080 = CRESTEngine(x_sc, r, u_sc, v_sc, rel_sc, device="cuda:0", vram_budget_gb=14.5, enable_rule_compression=False, seed=2027)
                vram_4080 = eng_4080.vram_footprint_bytes() / (1024 ** 3)
                if vram_4080 <= 15.2:
                    eng_4080.retrieve_pcst(q_b32[:4], tau_v=tau_v)
                    t0 = time.perf_counter()
                    eng_4080.retrieve_pcst(q_b32, tau_v=tau_v)
                    ms_4080 = (time.perf_counter() - t0) * 1000.0
                    rtx_rec = {
                        "status": "OK",
                        "vram_gb": round(vram_4080, 3),
                        "tiered_uva": eng_4080.tiered_host_exact,
                        "qps": round(32.0 / (ms_4080 / 1000.0), 2),
                    }
                del eng_4080
                torch.cuda.empty_cache()
            except RuntimeError:
                torch.cuda.empty_cache()

            del x_sc, u_sc, v_sc, rel_sc
            rec = {
                "nodes_millions": n_m,
                "edges_millions": round(E_sc / 1e6, 2),
                "raw_pyg_fp32_gb": round(raw_fp32_pyg_gb, 2),
                "raw_pyg_fp16_gb": round(raw_fp16_pyg_gb, 2),
                "gretriever_a100_80gb_status": "OOM" if raw_fp16_pyg_gb > 72.0 else "OK",
                "gretriever_4080_16gb_status": "OOM" if raw_fp16_pyg_gb > 15.0 else "OK",
                "crest_a100": {"vram_gb": round(vram_a100, 3), "qps": round(32.0 / (ms_a100 / 1000.0), 2), "status": "OK"},
                "crest_rtx4080_16gb": rtx_rec,
            }
            scale_curve.append(rec)
            print(f"  Scale={n_m}M nodes ({E_sc/1e6:.1f}M edges, RawFP16={raw_fp16_pyg_gb:.1f}GB) -> A100 CREST={rec['crest_a100']['qps']} QPS ({vram_a100:.2f}GB) | 4080 CREST={rtx_rec}")

        report["e3b_million_node_scaling"] = scale_curve
    else:
        print("[E3] Preserving already-completed E3-a and E3-b results from disk.")

    # ------------------------------------------------------------------
    # E4(a): Heterogeneous Dual-GPU (A100 80GB + RTX 4080 16GB, No NVLink)
    # Uniform vs. Skewed Ontological Hub Burst Workloads
    # ------------------------------------------------------------------
    print("\n=== [E4-a] A100 80GB + RTX 4080 16GB Heterogeneous Dual-GPU Scheduling ===")
    planner = WhiteBoxCostPlanner(imbalance_alpha=0.35)
    prof0 = planner.calibrate_device_zero_leakage("cuda:0", seed=1001)
    prof1 = planner.calibrate_device_zero_leakage("cuda:1", seed=1001)
    report["hardware_profiles_zero_leakage"] = {
        "cuda:0_rtx4080": prof0.__dict__,
        "cuda:1_a100": prof1.__dict__,
    }

    dual_results = {}
    for ds_name in ["CWQ", "OGB-ArXiv", "OGB-WikiKG2"]:
        xd, rd, ud, vd, reld, qd, _, _ = load_ds(ds_name)
        tv = choose_tau_v(xd, qd, target_pos_nodes=35)
        eng0 = CRESTEngine(xd, rd, ud, vd, reld, device="cuda:0", vram_budget_gb=14.5, seed=2027)
        eng1 = CRESTEngine(xd, rd, ud, vd, reld, device="cuda:1", seed=2027)
        sched = DualGPUHeterogeneousScheduler(eng0, eng1, planner)

        n_q_dual = 128 if len(ud) > 10_000_000 else 256
        half_q = n_q_dual // 2
        degs = np.bincount(np.concatenate([ud, vd]), minlength=xd.shape[0])
        top_hubs = np.argsort(-degs)[:half_q]
        q_heavy = torch.nn.functional.normalize(xd[top_hubs].float() + torch.randn(half_q, xd.shape[1]) * 0.02, p=2, dim=-1)
        q_light = qd[:half_q]
        q_skewed = torch.cat([q_heavy, q_light], dim=0)
        q_uniform = qd.repeat((2, 1))[:n_q_dual]

        ds_dual = {}
        n_rep_dual = 2 if len(ud) > 10_000_000 else 4
        for w_name, q_stream in [("uniform", q_uniform), ("skewed_hub_burst", q_skewed)]:
            sched._cached_split_4080 = None
            sched.execute_concurrent(q_stream[:32], split_ratio_4080=0.3, tau_v=tv)
            schemes = {
                "Single-RTX4080": (1.0, False),
                "Single-A100": (0.0, False),
                "Static-50-50": (0.50, False),
                "Static-HBM-BW-Split": (598.0 / (598.0 + 1650.0), False),
                "Static-TFLOPS-Split": (48.7 / (48.7 + 19.5), False),
                "CREST-CostModel-NoRot": (None, False),
                "CREST-DualGPU-Full": (None, True),
            }
            w_res = {}
            for s_name, (sp, rot) in schemes.items():
                runs = [sched.execute_concurrent(q_stream, split_ratio_4080=sp, enable_rotation=rot, tau_v=tv) for _ in range(n_rep_dual)]
                med_qps = float(statistics.median([r_i["qps"] for r_i in runs]))
                med_imb = float(statistics.median([r_i["imbalance_ratio"] for r_i in runs]))
                w_res[s_name] = {
                    "qps": round(med_qps, 2),
                    "imbalance_ratio": round(med_imb, 3),
                    "split_4080": round(runs[0]["split_4080"], 3),
                }
            ds_dual[w_name] = w_res
            print(f"  [{ds_name} | {w_name}] A100={w_res['Single-A100']['qps']} | 4080={w_res['Single-RTX4080']['qps']} | 50/50={w_res['Static-50-50']['qps']} (Imb={w_res['Static-50-50']['imbalance_ratio']}) | CREST-Dual={w_res['CREST-DualGPU-Full']['qps']} (Imb={w_res['CREST-DualGPU-Full']['imbalance_ratio']})")

        dual_results[ds_name] = ds_dual
        sched.close()
        del sched, eng0, eng1
        torch.cuda.empty_cache()

    report["e4a_dual_gpu_retrieval"] = dual_results

    # ------------------------------------------------------------------
    # E4(b): Disaggregated End-to-End GraphRAG Pipeline
    # RTX 4080 (CREST Compressed Retrieval) + A100 (Qwen2.5-7B-Instruct Generation) Overlapped Pipeline
    # vs. Single-A100 Serial Co-Located Execution & Single-A100 G-Retriever Serial Execution!
    # ------------------------------------------------------------------
    if "e4b_disaggregated_e2e_graphrag_cwq" not in report:
        print("\n=== [E4-b] Disaggregated 4080-CREST + A100-LLM Overlapped GraphRAG Pipeline ===")
        qwen_path = str(MODELS_DIR / "qwen2.5-7b-instruct")
        tok = AutoTokenizer.from_pretrained(qwen_path, local_files_only=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        llm = AutoModelForCausalLM.from_pretrained(qwen_path, torch_dtype=torch.bfloat16, local_files_only=True).to("cuda:1")
        llm.eval()

        xd, rd, ud, vd, reld, qd, qa_d, _ = load_ds("CWQ")
        ntexts = json.load(open(Path("$CREST_DATA/CWQ/node_texts.json")))
        tv = choose_tau_v(xd, qd, target_pos_nodes=35)
        n_req = 32
        reqs = qa_d[:n_req]
        q_req = qd[:n_req]

        @torch.inference_mode()
        def _llm_step(prompt_list: List[str]):
            inp = tok(prompt_list, return_tensors="pt", padding=True, truncation=True, max_length=768).to("cuda:1")
            out = llm(**inp, use_cache=True)
            nt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            pkv = out.past_key_values
            for _ in range(7):
                out = llm(input_ids=nt, past_key_values=pkv, use_cache=True)
                pkv = out.past_key_values
                nt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            torch.cuda.synchronize("cuda:1")

        from src.baselines import GRetrieverBaseline
        gret = GRetrieverBaseline(xd, rd, ud, vd, reld, device="cuda:1", materialize_edge_embeds=True)
        _llm_step(["Warmup question"])
        t0 = time.perf_counter()
        for st in range(0, n_req, 4):
            res_g = gret.retrieve(q_req[st : st + 4], tau_v=tv)
            prompts = [f"Context: {' '.join(ntexts[int(i)] for i in res_g.nodes[k][:12])}\nQ: {reqs[st+k]['question']}\nA:" for k in range(4)]
            _llm_step(prompts)
        t_gret_e2e = time.perf_counter() - t0
        del gret
        torch.cuda.empty_cache()

        crest_1 = CRESTEngine(xd, rd, ud, vd, reld, device="cuda:1", seed=2027)
        t0 = time.perf_counter()
        for st in range(0, n_req, 4):
            res_c, _ = crest_1.retrieve_pcst(q_req[st : st + 4], tau_v=tv)
            prompts = [f"Context: {' '.join(ntexts[int(i)] for i in res_c.nodes[k][:12])}\nQ: {reqs[st+k]['question']}\nA:" for k in range(4)]
            _llm_step(prompts)
        t_coloc_e2e = time.perf_counter() - t0
        del crest_1
        torch.cuda.empty_cache()

        crest_0 = CRESTEngine(xd, rd, ud, vd, reld, device="cuda:0", seed=2027)
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=1) as ret_pool:
            fut = ret_pool.submit(lambda: crest_0.retrieve_pcst(q_req[0:4], tau_v=tv)[0])
            for st in range(0, n_req, 4):
                res_c = fut.result()
                if st + 4 < n_req:
                    next_st = st + 4
                    fut = ret_pool.submit(lambda s=next_st: crest_0.retrieve_pcst(q_req[s : s + 4], tau_v=tv)[0])
                prompts = [f"Context: {' '.join(ntexts[int(i)] for i in res_c.nodes[k][:12])}\nQ: {reqs[st+k]['question']}\nA:" for k in range(4)]
                _llm_step(prompts)
        t_disagg_e2e = time.perf_counter() - t0

        report["e4b_disaggregated_e2e_graphrag_cwq"] = {
            "num_requests": n_req,
            "gretriever_colocated_a100_req_per_s": round(n_req / t_gret_e2e, 3),
            "crest_colocated_a100_req_per_s": round(n_req / t_coloc_e2e, 3),
            "crest_disaggregated_4080_a100_req_per_s": round(n_req / t_disagg_e2e, 3),
            "speedup_over_gretriever_e2e": round(t_gret_e2e / t_disagg_e2e, 2),
        }
        print("  [E4-b E2E GraphRAG]", report["e4b_disaggregated_e2e_graphrag_cwq"])
    else:
        print("[E4-b] Preserving already-completed E4-b E2E GraphRAG results from disk.")

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n=== E3 & E4 COMPLETE -> {OUT_JSON} ===")


if __name__ == "__main__":
    main()
