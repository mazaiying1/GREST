#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"

mkdir -p "$REPO_ROOT/results" "$REPO_ROOT/figures"

echo ">>> [0/8] RUNNING 45-CASE EXACTNESS & ADVERSARIAL UNIT TEST SUITE..."
pytest -q tests/test_crest_exactness.py

if [ ! -f "${CREST_DATA:-$REPO_ROOT/data}/manifest.json" ]; then
    echo ">>> [PREP] DOWNLOADING & ENCODING 10 PUBLIC DATASETS WITH BAAI/bge-m3..."
    python -u scripts/prepare_datasets.py
fi

echo ">>> [1/8] RUNNING E0 MOTIVATION..."
python -u bench/e0_motivation.py

echo ">>> [2/8] RUNNING E1 MAIN THROUGHPUT (10 DATASETS x 2 MODES x 2 GPUS)..."
python -u bench/e1_main_throughput.py

echo ">>> [3/8] RUNNING E3 & E4 MEMORY CLIFF, SCALING & HETEROGENEOUS DUAL-GPU..."
python -u bench/e3_e4_memory_and_dualgpu.py

echo ">>> [4/8] RUNNING E5 & E6 MULTI-HOP DELTA REUSE & 6-STAGE PURE-CUDA ABLATION..."
python -u bench/e5_e6_reuse_and_ablation.py

echo ">>> [5/8] RUNNING E7, E8 & E9 ZERO-LEAKAGE COST MODEL, STREAMING UPDATES & NCU PMU..."
python -u bench/e7_e8_e9_cost_update_ncu.py

echo ">>> [6/8] RUNNING E10 PROGRESSIVE CASCADE, STREAMING CHURN & sensitivity SUPPLEMENT..."
python -u bench/e10_supplement.py

echo ">>> [7/8] RUNNING E2 DOWNSTREAM MULTI-HOP KGQA WITH QWEN2.5-7B & LLAMA-3.1-8B..."
python -u bench/e2_downstream_kgqa_llm.py

echo ">>> [8/8] GENERATING VECTOR PUBLICATION FIGURES 1-7..."
python -u scripts/plot_all_figures.py

ls -lh "$REPO_ROOT/results/" "$REPO_ROOT/figures/"
echo "=== ALL CREST EXPERIMENTS & FIGURES COMPLETED SUCCESSFULLY ==="
