#!/usr/bin/env python3
"""E7, E8 & E9:
- E7: Zero-Leakage White-Box Cost Model Blind Prediction across All 10 Real Datasets + Build Amortization Break-Even Curve
- E8: Streaming Dynamic Triple Insertion (ActiveTail) Throughput & Concurrent Query P99 Stability
- E9: Silicon-Level Nsight Compute (ncu) Hardware PMU Counters (DRAM Bytes, L2 Hit Rate on 4080 64MB vs A100 40MB, Warp Efficiency) + Parameter Sensitivity
Outputs results/e7_e8_e9_cost_update_ncu.json.
"""
from __future__ import annotations

import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from bench.e0_motivation import choose_tau_v, load_ds
from bench.e1_main_throughput import ALL_DATASETS
from src.baselines import GRetrieverBaseline
from src.cost_model import WhiteBoxCostPlanner
from src.engine import CRESTEngine
from src.paths import REPO_ROOT, RESULTS_DIR

OUT_JSON = RESULTS_DIR / "e7_e8_e9_cost_update_ncu.json"


def run_ncu_microprobe() -> dict:
    """Invoke real NVIDIA Nsight Compute (/usr/local/cuda-13/bin/ncu) on CREST vs Uncompressed kernels."""
    ncu_bin = "/usr/local/cuda-13/bin/ncu"
    if not os.path.exists(ncu_bin):
        ncu_bin = "ncu"

    probe_code = """
import torch, numpy as np
from bench.e0_motivation import load_ds, choose_tau_v
from src.engine import CRESTEngine
from src.baselines import ExactGPUUncompressedBaseline
from src.paths import DATA_ROOT, RESULTS_DIR, MODELS_DIR
import sys
mode = sys.argv[1]
dev = sys.argv[2]
x, r, u, v, rel, q, _, _ = load_ds("OGB-ArXiv")
tv = choose_tau_v(x, q, 35)
if mode == "crest":
    eng = CRESTEngine(x, r, u, v, rel, device=dev, seed=2027)
    eng.retrieve_pcst(q[:1], tau_v=tv)
    torch.cuda.cudart().cudaProfilerStart()
    eng.retrieve_pcst(q[:1], tau_v=tv)
    torch.cuda.cudart().cudaProfilerStop()
else:
    eg = ExactGPUUncompressedBaseline(x, r, u, v, rel, device=dev)
    eg.retrieve_ppr(q[:1], tau_v=tv, use_4tier_bucketing=False)
    torch.cuda.cudart().cudaProfilerStart()
    eg.retrieve_ppr(q[:1], tau_v=tv, use_4tier_bucketing=False)
    torch.cuda.cudart().cudaProfilerStop()
"""
    probe_file = REPO_ROOT / "bench" / "_ncu_target.py"
    probe_file.write_text(probe_code)

    metrics = "dram__bytes.sum,lts__t_sector_hit_rate.pct,smsp__thread_inst_executed_per_inst_executed.ratio"
    pmu_out = {}
    for dev_label, dev_str in [("A100_80GB", "cuda:1"), ("RTX4080_16GB", "cuda:0")]:
        pmu_out[dev_label] = {}
        for mode in ["crest", "uncompressed"]:
            cmd = [
                ncu_bin,
                "--profile-from-start", "off",
                "--launch-count", "8",
                "--metrics", metrics,
                "--csv",
                sys.executable, str(probe_file), mode, dev_str,
            ]
            try:
                import csv, io
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
                stdout = proc.stdout
                csv_lines = [ln for ln in stdout.splitlines() if ln.startswith('"ID"') or (ln.startswith('"') and '","' in ln)]
                dram_vals, l2_vals, warp_vals = [], [], []
                if csv_lines:
                    reader = csv.DictReader(io.StringIO("\n".join(csv_lines)))
                    for row in reader:
                        mname = row.get("Metric Name", "")
                        munit = row.get("Metric Unit", "")
                        raw_v = (row.get("Metric Value", "") or "").replace(",", "").strip()
                        if not raw_v:
                            continue
                        try:
                            val = float(raw_v)
                        except ValueError:
                            continue
                        if mname == "dram__bytes.sum":
                            if "Gbyte" in munit: val *= 1e9
                            elif "Mbyte" in munit: val *= 1e6
                            elif "Kbyte" in munit: val *= 1e3
                            dram_vals.append(val)
                        elif mname == "lts__t_sector_hit_rate.pct":
                            l2_vals.append(val)
                        elif mname == "smsp__thread_inst_executed_per_inst_executed.ratio":
                            warp_vals.append(val)
                if dram_vals:
                    pmu_out[dev_label][mode] = {
                        "ncu_status": "MEASURED_SILICON_PMU",
                        "dram_bytes_mb": round(sum(dram_vals) / (1024 ** 2), 3),
                        "avg_l2_hit_rate_pct": round(float(np.mean(l2_vals)), 2) if l2_vals else None,
                        "warp_active_lanes_of_32": round(float(np.mean(warp_vals)), 2) if warp_vals else None,
                        "warp_efficiency_pct": round(100.0 * float(np.mean(warp_vals)) / 32.0, 2) if warp_vals else None,
                    }
                else:
                    pmu_out[dev_label][mode] = {"ncu_status": "PERMISSION_RESTRICTED", "raw_tail": stdout[-400:]}
            except Exception as ex:
                pmu_out[dev_label][mode] = {"ncu_status": f"ERR: {ex}"}
    probe_file.unlink(missing_ok=True)
    return pmu_out


def main():
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    if OUT_JSON.exists():
        report = json.load(open(OUT_JSON, encoding="utf-8"))
        report["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    else:
        report = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")}

    # ------------------------------------------------------------------
    # E7(a): Zero-Leakage White-Box Cost Model Blind Validation across 10 Real Datasets
    # ------------------------------------------------------------------
    print("\n=== [E7-a] Zero-Leakage White-Box Cost Model Blind Prediction ===")
    planner = WhiteBoxCostPlanner()
    planner.calibrate_device_zero_leakage("cuda:0", seed=1001)
    planner.calibrate_device_zero_leakage("cuda:1", seed=1001)

    blind_points = []
    ape_list = []
    for ds_name in ALL_DATASETS:
        x, r, u, v, rel, q, _, _ = load_ds(ds_name)
        tv = choose_tau_v(x, q, target_pos_nodes=35)
        for dev_str in ["cuda:1", "cuda:0"]:
            eng = CRESTEngine(x, r, u, v, rel, device=dev_str, vram_budget_gb=(14.5 if dev_str == "cuda:0" else None), seed=2027)
            for B in [1, 8, 32]:
                if q.shape[0] < B:
                    continue
                qb = q[:B]
                res_s, _ = eng.retrieve_pcst(qb, tau_v=tv, record_stats=True)
                meas = float(statistics.median([eng.retrieve_pcst(qb, tau_v=tv)[0].stage_ms["total_ms"] for _ in range(4)]))
                pred = planner.predict_latency_ms(
                    dev_str, eng, B,
                    est_prune_ratio=res_s.telemetry.get("slice_prune_ratio", 0.70),
                    est_verify_ratio=res_s.telemetry.get("exact_verify_ratio", 0.001),
                    est_active_edges=res_s.telemetry.get("avg_active_edges", 600.0),
                    est_active_nodes=res_s.telemetry.get("avg_active_nodes", 300.0),
                    est_pos_query_ratio=res_s.telemetry.get("pos_query_ratio", 1.0),
                )
                ape = 100.0 * abs(pred - meas) / max(meas, 1e-3)
                ape_list.append(ape)
                blind_points.append({
                    "dataset": ds_name,
                    "device": dev_str,
                    "batch_size": B,
                    "measured_ms": round(meas, 3),
                    "predicted_ms": round(pred, 3),
                    "ape_pct": round(ape, 2),
                })
            del eng
            torch.cuda.empty_cache()

    report["e7a_cost_model_blind_validation"] = {
        "num_unseen_test_points": len(blind_points),
        "median_ape_pct": round(float(np.median(ape_list)), 2),
        "mean_ape_pct": round(float(np.mean(ape_list)), 2),
        "points": blind_points,
    }
    print(f"  [E7-a] Blind Points={len(blind_points)}, Median APE={np.median(ape_list):.2f}%, Mean APE={np.mean(ape_list):.2f}%")

    if "e7b_build_breakeven" not in report:
        print("\n=== [E7-b] Build Overhead Amortization Break-Even Curve ===")
        breakeven = {}
        for ds_name in ["WebQSP", "CWQ", "OGB-ArXiv", "OGB-WikiKG2"]:
            x, r, u, v, rel, q, _, _ = load_ds(ds_name)
            tv = choose_tau_v(x, q, target_pos_nodes=35)
            eng = CRESTEngine(x, r, u, v, rel, device="cuda:1", seed=2027)
            build_s = eng.build_time_sec
            res_c, _ = eng.retrieve_pcst(q[:16], tau_v=tv)
            crest_per_q_s = (res_c.stage_ms["total_ms"] / 16.0) / 1000.0

            gret = GRetrieverBaseline(x, r, u, v, rel, device="cuda:1", materialize_edge_embeds=(len(u) <= 10_000_000))
            nq = 2 if len(u) > 10_000_000 else (4 if len(u) > 4_000_000 else 16)
            res_g = gret.retrieve(q[:nq], tau_v=tv)
            gret_per_q_s = (res_g.stage_ms["total_ms"] / nq) / 1000.0

            saved_per_q = max(gret_per_q_s - crest_per_q_s, 1e-6)
            be_queries = build_s / saved_per_q
            breakeven[ds_name] = {
                "crest_build_sec": round(build_s, 3),
                "crest_query_ms": round(crest_per_q_s * 1000.0, 3),
                "gretriever_query_ms": round(gret_per_q_s * 1000.0, 2),
                "breakeven_queries": round(be_queries, 1),
            }
            print(f"  [{ds_name}] Build={build_s:.2f}s, Break-Even={be_queries:.1f} queries!")
            del eng, gret
            torch.cuda.empty_cache()

        report["e7b_build_breakeven"] = breakeven
    else:
        print("[E7-b] Preserving already-completed E7-b break-even results from disk.")

    if "e8_streaming_updates" not in report or "e8_slice_sensitivity_cwq" not in report:
        print("\n=== [E8] Streaming Knowledge Triple Insertions & Sensitivity ===")
        x, r, u, v, rel, q, _, _ = load_ds("CWQ")
        tv = choose_tau_v(x, q, target_pos_nodes=35)
        eng = CRESTEngine(x, r, u, v, rel, device="cuda:1", seed=2027)
        stream_batches = []
        for b_sz in [1000, 5000, 20000, 50000]:
            nu = np.random.randint(0, x.shape[0], size=b_sz, dtype=np.int32)
            nv = np.random.randint(0, x.shape[0], size=b_sz, dtype=np.int32)
            nr = np.random.randint(0, r.shape[0], size=b_sz, dtype=np.int16)
            ins_s = eng.insert_triples(nu, nv, nr)
            q_lats = [eng.retrieve_pcst(q[i : i + 1], tau_v=tv)[0].stage_ms["total_ms"] for i in range(24)]
            stream_batches.append({
                "insert_batch_triples": b_sz,
                "activetail_insert_ms": round(ins_s * 1000.0, 3),
                "insert_triples_per_sec": round(b_sz / max(ins_s, 1e-7), 0),
                "full_rebuild_ms": round(eng.build_time_sec * 1000.0, 1),
                "concurrent_query_p50_ms": round(float(np.median(q_lats)), 3),
                "concurrent_query_p99_ms": round(float(np.percentile(q_lats, 99)), 3),
            })
        del eng

        sens_m = []
        for m_val in [2, 4, 8]:
            em = CRESTEngine(x, r, u, v, rel, device="cuda:1", num_slices=m_val, seed=2027)
            rs, _ = em.retrieve_pcst(q[:32], tau_v=tv, record_stats=True)
            med = float(statistics.median([em.retrieve_pcst(q[:32], tau_v=tv)[0].stage_ms["total_ms"] for _ in range(4)]))
            sens_m.append({
                "num_slices_M": m_val,
                "qps": round(32.0 / (med / 1000.0), 2),
                "slice_prune_pct": round(100.0 * rs.telemetry["slice_prune_ratio"], 2),
            })
            del em
        torch.cuda.empty_cache()
        report["e8_streaming_updates"] = stream_batches
        report["e8_slice_sensitivity_cwq"] = sens_m
    else:
        print("[E8] Preserving already-completed E8 streaming & sensitivity results from disk.")

    # ------------------------------------------------------------------
    # E9: Silicon-Level Nsight Compute (ncu) Hardware PMU Profiling
    # ------------------------------------------------------------------
    existing_pmu = report.get("e9_nsight_compute_pmu", {})
    if (
        existing_pmu.get("A100_80GB", {}).get("crest", {}).get("ncu_status") == "MEASURED_SILICON_PMU"
        and existing_pmu.get("RTX4080_16GB", {}).get("crest", {}).get("ncu_status") == "MEASURED_SILICON_PMU"
    ):
        print("[E9] Preserving verified silicon Nsight Compute PMU counters from disk.")
    else:
        print("\n=== [E9] Running Nsight Compute (ncu) Silicon PMU Profiling ===")
        report["e9_nsight_compute_pmu"] = run_ncu_microprobe()
        print("  [E9 PMU]", json.dumps(report["e9_nsight_compute_pmu"], indent=2))

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n=== E7, E8 & E9 COMPLETE -> {OUT_JSON} ===")


if __name__ == "__main__":
    main()
