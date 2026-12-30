#!/usr/bin/env bash
# Modular end-to-end reproduction pipeline for:
#   "Shielding-to-focusing transition in shock-induced collapse of near-wall
#    cavitation bubble layers" (2026).
#
# Usage:
#   ./reproduce_all.sh [--build] [--validate] [--campaigns] [--supplemental]
#                      [--flagships] [--theory] [--figures] [--manuscript] [--all]
#
# Environment variable overrides (optional):
#   CXX=g++
#   NVCC=nvcc
#   CUDA_ARCH=sm_86
#   PYTHON=python3
#   TECTONIC=tectonic

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CXX="${CXX:-g++}"
NVCC="${NVCC:-nvcc}"
CUDA_ARCH="${CUDA_ARCH:-sm_86}"
PYTHON="${PYTHON:-python3}"
TECTONIC="${TECTONIC:-tectonic}"

DO_BUILD=0
DO_VALIDATE=0
DO_CAMPAIGNS=0
DO_SUPPLEMENTAL=0
DO_FLAGSHIPS=0
DO_THEORY=0
DO_FIGURES=0
DO_MANUSCRIPT=0

usage() {
    cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Modular reproduction stages:
  --build         Compile CPU (src/solver) and CUDA FP64 (src/solver_gpu) solvers
  --validate      Run verification benchmarks B1-B4 (src/validation.py)
  --campaigns     Run Campaigns A, B, C on GPU + QA check (run_campaigns.py, verify_results.py)
  --supplemental  Run supplemental GPU suites (src/run_supplemental.py --all)
  --flagships     Run 6 high-resolution GPU flagships (src/run_flagships.py)
  --theory        Fit 3-regime model & build supplementary tables
  --figures       Regenerate Figures 1-10 (src/generate_figures.py)
  --manuscript    Compile main.pdf and supplementary.pdf
  --all           Run all stages above in sequence
  -h, --help      Show this help message and exit
EOF
}

if [[ $# -eq 0 ]]; then
    usage
    exit 1
fi

for arg in "$@"; do
    case "$arg" in
        --build)        DO_BUILD=1 ;;
        --validate)     DO_VALIDATE=1 ;;
        --campaigns)    DO_CAMPAIGNS=1 ;;
        --supplemental) DO_SUPPLEMENTAL=1 ;;
        --flagships)    DO_FLAGSHIPS=1 ;;
        --theory)       DO_THEORY=1 ;;
        --figures)      DO_FIGURES=1 ;;
        --manuscript)   DO_MANUSCRIPT=1 ;;
        --all)
            DO_BUILD=1
            DO_VALIDATE=1
            DO_CAMPAIGNS=1
            DO_SUPPLEMENTAL=1
            DO_FLAGSHIPS=1
            DO_THEORY=1
            DO_FIGURES=1
            DO_MANUSCRIPT=1
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Error: unknown option '$arg'" >&2
            usage >&2
            exit 1
            ;;
    esac
done

run_py() {
    env -u LD_LIBRARY_PATH "$PYTHON" "$@"
}

run_tectonic() {
    env -u LD_LIBRARY_PATH "$TECTONIC" "$@"
}

if [[ $DO_BUILD -eq 1 ]]; then
    echo "=== [1/8] Building CPU and CUDA FP64 solvers ==="
    make -C "$ROOT/src" CXX="$CXX"
    "$NVCC" -O3 -std=c++17 -arch="$CUDA_ARCH" -ccbin "$CXX" \
        -Xcompiler "-static-libstdc++ -static-libgcc" \
        -o "$ROOT/src/solver_gpu" "$ROOT/src/solver_gpu.cu" -lm
    echo "Built: $ROOT/src/solver and $ROOT/src/solver_gpu"
fi

if [[ $DO_VALIDATE -eq 1 ]]; then
    echo "=== [2/8] Running verification benchmarks (B1-B4) ==="
    run_py "$ROOT/src/validation.py"
fi

if [[ $DO_CAMPAIGNS -eq 1 ]]; then
    echo "=== [3/8] Running parametric Campaigns A, B, and C (GPU) ==="
    run_py "$ROOT/src/run_campaigns.py" all --gpu
    echo "--- Running QA verification (verify_results.py) ---"
    run_py "$ROOT/src/verify_results.py"
fi

if [[ $DO_SUPPLEMENTAL -eq 1 ]]; then
    echo "=== [4/8] Running supplemental GPU suites ==="
    run_py "$ROOT/src/run_supplemental.py" --all
fi

if [[ $DO_FLAGSHIPS -eq 1 ]]; then
    echo "=== [5/8] Running 6 high-resolution GPU flagships ==="
    run_py "$ROOT/src/run_flagships.py"
fi

if [[ $DO_THEORY -eq 1 ]]; then
    echo "=== [6/8] Fitting 3-regime theory & generating supplementary tables ==="
    run_py "$ROOT/src/theory_analysis.py"
    run_py "$ROOT/src/build_supplementary_tables.py"
fi

if [[ $DO_FIGURES -eq 1 ]]; then
    echo "=== [7/8] Generating Figures 1-10 ==="
    run_py "$ROOT/src/generate_figures.py"
fi

if [[ $DO_MANUSCRIPT -eq 1 ]]; then
    echo "=== [8/8] Compiling LaTeX documents with tectonic ==="
    (
        cd "$ROOT/manuscript"
        run_tectonic main.tex
        run_tectonic supplementary.tex
    )
    echo "Compiled: main.pdf and supplementary.pdf"
fi

echo "=== Done ==="
