# CREST: Accelerating Attributed Subgraph Retrieval for GraphRAG via Dual-Compressed Pruning and GPU Moat-Push Execution

This repository provides the official, double-blind anonymous artifact for **CREST**, including:
1. **C++/CUDA & Python Engine (`src/`)**:
   - **OntoSLAP Dual-Compressed Storage**: Relation-codebook homomorphic scoring, 32-lane warp-interleaved `INT8` residual slice tiles with ULP-safe upward norm guards, shared-predicate biclique virtual rule contraction, and GPU-Host UVA tiering with an `ActiveTail` streaming ring buffer and tombstone deletion mask.
   - **WarpMoat-Push Decompression-Free GPU Pipeline**: Progressive zero-prize slice cascade (`Stage X`), half-radius moat horizon localization (`Stage Y`), and block-cooperative event-driven Goemans-Williamson PCST plus 4-tier bucketed signed-push $\varepsilon$-PPR (`Stage Z`), along with multi-hop delta-moat session reuse.
   - **Zero-Leakage Multi-GPU Planner**: Analytical memory-hierarchy and PCIe cost model ($\text{MdAPE} = 11.86\%$ across 60 out-of-sample configurations) with skew-aware dual-GPU routing and disaggregated retrieval-LLM pipeline overlap.
2. **Hardware-Verified Experimental Logs (`results/*.json`) & Publication Figures (`figures/*.pdf`)**:
   - All pre-recorded raw JSON outputs from our dual-GPU server (`NVIDIA A100 80GB` + `NVIDIA GeForce RTX 4080 16GB`, CUDA 13.1) and the standalone plotting script (`scripts/plot_all_figures.py`) that deterministically reproduces Figures 1–7 directly from `results/*.json`.
3. **End-to-End Dataset Pipeline & 45-Case Exactness Test Suite (`scripts/`, `tests/`, `bench/`)**:
   - Automated public dataset downloader (`scripts/download_raw_datasets.py`), `BAAI/bge-m3` embedding preprocessor (`scripts/prepare_datasets.py`), 45-test exactness and adversarial boundary verification suite (`tests/test_crest_exactness.py`), and the full benchmark suite (`bench/`).

---

## Repository Structure

```text
CREST/
├── src/
│   ├── csrc/
│   │   ├── crest_kernels.cu       # Custom CUDA kernels (Stage X DP4A cascade, Stage Y moat BFS, Stage Z PCST & 4-tier PPR)
│   │   └── omp_baselines.cpp      # 64-thread OpenMP C++ baselines (exact PPR push, DDE BFS, parallel prize kernels)
│   ├── engine.py                  # CRESTEngine: OntoSLAP builder, WarpMoat-Push execution, ActiveTail updates, multi-hop reuse
│   ├── baselines.py               # 7 baselines (G-Retriever, HippoRAG 2, SubgraphRAG, LightRAG, GraphRAG-LSH/PQ, Exact-GPU-Uncomp, DiskANN-Graph)
│   ├── cost_model.py              # Zero-leakage white-box memory-hierarchy cost planner & heterogeneous dual-GPU scheduler
│   ├── cuda_ext.py                # Ninja JIT compiler for CUDA & OpenMP C++ extensions
│   └── paths.py                   # Environment-overridable repository paths (CREST_DATA, CREST_RESULTS, CREST_MODELS, CREST_BUILD)
├── bench/
│   ├── e0_motivation.py           # Motivation profiling (Table 1 & Section 2 bottleneck breakdown)
│   ├── e1_main_throughput.py      # Main 10-dataset x 8-system x 2-mode x 2-GPU benchmark (Tables 2-3, Figure 5)
│   ├── e2_downstream_kgqa_llm.py  # Downstream multi-hop KGQA with Qwen2.5-7B-Instruct & Llama-3.1-8B-Instruct (Table 4)
│   ├── e3_e4_memory_and_dualgpu.py# VRAM budget cliff, 10M-entity scaling, A100+4080 skew routing & disaggregated overlap (Figure 6)
│   ├── e5_e6_reuse_and_ablation.py# Multi-hop delta reuse vs. SubGCache & 6-stage pure-CUDA additive ablation (Figure 7a-c, Table 5)
│   ├── e7_e8_e9_cost_update_ncu.py# Zero-leakage cost model validation, build amortization & Nsight Compute silicon PMU (Figure 7d, Table 6)
│   └── e10_supplement.py          # Progressive slice cascade, 10-checkpoint streaming churn & parameter sensitivity (Table 7)
├── tests/
│   └── test_crest_exactness.py    # 45 unit & adversarial tests verifying Theorems 1-4 (0% false negatives, 100% oracle exactness)
├── scripts/
│   ├── download_raw_datasets.py   # Selective HTTP-Range downloader for all 10 public datasets (~760 MB raw download)
│   ├── prepare_datasets.py        # Encodes all 10 datasets into 1,024-D FP16 BAAI/bge-m3 tensors under $CREST_DATA
│   ├── plot_all_figures.py        # Deterministically generates Figures 1-7 in figures/ from results/*.json
│   └── run_all_experiments.sh     # End-to-end automated verification, benchmark execution, and figure plotting script
├── results/                       # Pre-recorded hardware JSON logs backing every table and figure in the paper
└── figures/                       # Vector PDF figures (fig1_paradigm.pdf .. fig7_reuse_ablation_pmu.pdf)
```

---

## Mapping Between Paper Artifacts and Repository Files

| Paper Table / Figure | Benchmark Script | Pre-Recorded Hardware Result Log |
| :--- | :--- | :--- |
| **Figures 1–4** (Conceptual & Architecture) | `scripts/plot_all_figures.py` | Vector synthesis (`figures/fig1_*.pdf` – `fig4_*.pdf`) |
| **Tables 2–3, Figure 5** (10-Dataset Footprint, QPS & Exactness) | `bench/e1_main_throughput.py` | `results/e1_main_throughput.json` |
| **Table 4** (Downstream Multi-Hop KGQA: Qwen2.5-7B & Llama-3.1-8B) | `bench/e2_downstream_kgqa_llm.py` | `results/e2_downstream_kgqa.json` |
| **Figure 6** (VRAM Cliff, 10M Scaling, Dual-GPU Skew, LLM Overlap) | `bench/e3_e4_memory_and_dualgpu.py` | `results/e3_e4_memory_and_dualgpu.json` |
| **Figure 7(a)–(c), Table 5** (Multi-Hop Reuse & Pure-CUDA Ablation) | `bench/e5_e6_reuse_and_ablation.py` | `results/e5_e6_reuse_and_ablation.json` |
| **Figure 7(d), Table 6** (Nsight Compute PMU, Cost Model & Streaming) | `bench/e7_e8_e9_cost_update_ncu.py` | `results/e7_e8_e9_cost_update_ncu.json` |
| **Section 6.5 & Appendix Table 7** (Slice Cascade, Churn & Sensitivity) | `bench/e10_supplement.py` | `results/e10_supplement.json` |

---

## Quick Start

### 1. Environment Setup

Requires **Linux (x86_64)**, **Python 3.10+**, **GCC 11+ with OpenMP**, and **CUDA Toolkit 12.1+ / 13.x** (`nvcc` in `PATH`).

```bash
pip install -r requirements.txt

# Build pcst_fast from source against pybind11 so it links cleanly with NumPy 2.x:
pip install --no-build-isolation --no-binary pcst_fast pcst_fast==1.0.10
```

### 2. Instant Figure Reproduction (No GPU Required)

All raw experimental logs from our dual-GPU server are included in `results/*.json`. You can regenerate all 7 vector PDF figures immediately on any machine:

```bash
python scripts/plot_all_figures.py
```

### 3. Run the 45-Case Exactness & Adversarial Unit Test Suite (Single CUDA GPU)

Compiles the custom CUDA (`src/csrc/crest_kernels.cu`) and OpenMP (`src/csrc/omp_baselines.cpp`) extensions via Ninja JIT and verifies Theorems 1–4 across 45 unit and adversarial stress tests (tie-heavy equal-cost graphs, disconnected components, power-law mega-hubs, signed $\varepsilon$-PPR residuals, and dynamic `ActiveTail` insertions/deletions):

```bash
PYTHONPATH=. pytest -q tests/test_crest_exactness.py
```

### 4. Download & Encode the 10 Public Datasets (~14 GB Preprocessed Footprint)

`scripts/prepare_datasets.py` automatically invokes `scripts/download_raw_datasets.py` to fetch the 10 public datasets from HuggingFace Datasets and Stanford SNAP OGB (`ExplaGraphs`, `WebQSP`, `CWQ`, `HotpotQA-KG`, `2WikiMQA-KG`, `MuSiQue-KG`, `OGB-BioKG`, `OGB-ArXiv`, `OGB-WikiKG2`, `OGB-Products`), encodes entity, relation, and query texts with `BAAI/bge-m3` (`1,024-D` FP16), and writes the tensors to `$CREST_DATA` (defaults to `./data`):

```bash
# Optional: store preprocessed tensors on fast SSD or RAM disk
export CREST_DATA=/path/to/fast_storage/crest_data

PYTHONPATH=. python scripts/prepare_datasets.py
```

### 5. Re-Run Full Hardware Benchmarks

- **Dual-GPU Configuration**: Our main evaluation scripts assume `cuda:0` is the 16 GB workstation GPU (`RTX 4080 16GB`) and `cuda:1` is the 80 GB datacenter GPU (`A100 80GB`). You can remap physical GPUs via `CUDA_VISIBLE_DEVICES`.
- **Downstream LLM Checkpoints (`bench/e2_downstream_kgqa_llm.py`)**: Place or symlink HuggingFace checkpoints for `Qwen/Qwen2.5-7B-Instruct` at `$CREST_MODELS/qwen2.5-7b-instruct` and `meta-llama/Llama-3.1-8B-Instruct` at `$CREST_MODELS/llama3.1-8b-instruct`.

```bash
bash scripts/run_all_experiments.sh
```

---

## License

Released under the [MIT License](LICENSE).
