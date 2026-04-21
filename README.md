# attention-openmp

A portfolio-ready C/OpenMP performance study of scaled single-head self-attention, built around a clean sequential baseline, staged OpenMP optimization, and benchmark-backed analysis on CIMS Linux.

## What This Project Shows

This repository treats a single-head self-attention forward pass as a systems-performance case study. The implementation starts from a reference serial path, adds a naive OpenMP version, and then iterates through locality and vectorization improvements to study how bottlenecks move across the pipeline.

The forward pass is:

1. `Q = X * WQ`
2. `K = X * WK`
3. `V = X * WV`
4. `S = Q * K^T`
5. `P = softmax(S / sqrt(DK))`
6. `O = P * V`

## Highlights

- Handwritten C11 implementation with OpenMP and a BLAS comparison path.
- Benchmark harness reports per-stage timings plus aggregate runtime statistics.
- Final optimized handwritten path (`C3`) combines tiling, fused scale-softmax, and explicit SIMD guidance.
- Public repo keeps both the code and the evidence: cleaned report assets, derived summaries, figures, and raw benchmark traces.

## Headline Result

At the main locked operating point (`N=1024`, `D=DK=DV=128`, `threads=4`, `tile_size=32`, `runs=20`, `warmup=2`), the strongest handwritten implementation (`C3`) reaches a median total runtime of `0.062799158 s`, compared with `0.219516136 s` for `omp_naive`.

That is roughly a `3.50x` end-to-end speedup for the optimized handwritten path at the project's primary comparison point.

| version | median total time (s) | notes |
| --- | ---: | --- |
| `omp_naive` | `0.219516136` | outer-row OpenMP baseline |
| `C2` | `0.209129608` | tiling + fused scale-softmax |
| `C3` | `0.062799158` | tiling + fused scale-softmax + SIMD |
| `blas_score_output` | `0.165116299` | BLAS-backed score/output comparison |

## Visual Snapshot

![Ablation total runtime comparison](results/figures/ablation_total.svg)

![Kernel-stage comparison](results/figures/stage_breakdown.svg)

## Repository Guide

- `src/`: attention kernels, benchmark harness, CLI entrypoint, and verification logic
- `include/`: public headers for tensors, matmul, softmax, benchmarking, and verification
- `tests/`: lightweight correctness and OpenMP/BLAS smoke tests
- `scripts/`: benchmark, rerun, plotting, and `perf` helpers
- `results/`: summary tables, figures, trust notes, and raw benchmark outputs
- `report/`: cleaned final report in Markdown and PDF form
- `docs/superpowers/`: repo-cleanup design and implementation notes for this polish pass

## Build And Verify

On Linux/CIMS-style environments:

```sh
make clean
make
./attention_main --verify
./test_small
./test_openmp
./test_blas
```

On macOS, install the Homebrew dependencies first:

```sh
brew install libomp openblas
make clean
make
```

The Makefile auto-detects Homebrew `libomp` and `openblas` paths on macOS and uses the standard OpenMP/OpenBLAS toolchain flags on Linux.

## Reproduce The Main Benchmark

```sh
export OMP_PROC_BIND=close
export OMP_PLACES=cores

./attention_main \
  --mode omp_opt \
  --N 1024 --D 128 --DK 128 --DV 128 \
  --threads 4 \
  --tile-size 32 \
  --runs 20 --warmup 2
```

For pinned repeated runs through the helper wrapper:

```sh
scripts/run_stable_bench.sh omp_opt 1024 4 20 2
```

## Results And Report

- Project summary and derived findings: [results/README.md](results/README.md)
- Final report assets: [report/README.md](report/README.md)
- Raw benchmark evidence: [results/raw-results/README.md](results/raw-results/README.md)

## Environment Note

The authoritative benchmark numbers in this repository were collected on `crunchy3`. Results on other machines may differ, but the build, verification flow, and benchmark scripts remain reproducible locally once the required compiler and BLAS dependencies are installed.
