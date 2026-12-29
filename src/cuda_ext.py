"""JIT/Cached CUDA & OpenMP C++ extension loaders for CREST (sm_80 A100 + sm_89 RTX 4080)."""
import os
from pathlib import Path
from torch.utils.cpp_extension import load

from src.paths import BUILD_DIR

_EXT = None
_OMP_EXT = None


def get_cuda_ext():
    global _EXT
    if _EXT is not None:
        return _EXT
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.0;8.9")
    csrc_dir = Path(__file__).resolve().parent / "csrc"
    build_dir = BUILD_DIR / "cuda_ext"
    build_dir.mkdir(parents=True, exist_ok=True)
    _EXT = load(
        name="crest_cuda",
        sources=[str(csrc_dir / "crest_kernels.cu")],
        build_directory=str(build_dir),
        extra_cflags=["-O3", "-std=c++17"],
        extra_cuda_cflags=[
            "-O3",
            "-gencode=arch=compute_80,code=sm_80",
            "-gencode=arch=compute_89,code=sm_89",
        ],
        verbose=False,
    )
    return _EXT


def get_omp_ext():
    global _OMP_EXT
    if _OMP_EXT is not None:
        return _OMP_EXT
    csrc_dir = Path(__file__).resolve().parent / "csrc"
    build_dir = BUILD_DIR / "omp_ext"
    build_dir.mkdir(parents=True, exist_ok=True)
    _OMP_EXT = load(
        name="crest_omp_baselines",
        sources=[str(csrc_dir / "omp_baselines.cpp")],
        build_directory=str(build_dir),
        extra_cflags=["-O3", "-std=c++17", "-fopenmp"],
        extra_ldflags=["-fopenmp"],
        verbose=False,
    )
    return _OMP_EXT
