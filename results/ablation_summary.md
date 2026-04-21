# Ablation Summary

This table isolates the handwritten OpenMP story only:

- `omp_naive`
- `C1` = tiling only
- `C2` = tiling + fused scale-softmax
- `C3` = tiling + fused scale-softmax + SIMD

All rows below use the same authoritative main working point:

- `N=1024`
- `D=DK=DV=128`
- `threads=4`
- `tile_size=32`
- `runs=20`
- `warmup=2`

## Authoritative Main-Point Ablation Table

| stage | total median (s) | score (s) | softmax (s) | output (s) | trust | interpretation |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| `omp_naive` | 0.219516136 | 0.078946270 | 0.008039688 | 0.097057992 | trusted | strong coarse-grained OpenMP baseline |
| `C1` | 0.376970971 | 0.577661803 | 0.042667914 | 0.517880481 | usable but noisy | authoritative reconstructed C1 rerun suffered large outlier noise and should not be over-weighted |
| `C2` | 0.209129608 | 0.093227399 | 0.008846811 | 0.079199393 | trusted | reconstructed C2 rerun slightly beat `omp_naive` by median total at this operating point |
| `C3` | 0.062799158 | 0.039247230 | 0.007226835 | 0.026689444 | trusted | first large end-to-end optimized win and strongest handwritten result |

## What This Supports

1. The authoritative rerun does not support using `C1` as clean headline evidence because its row is outlier-heavy.
2. `C2` slightly outperformed `omp_naive` by `median_total_time` at the main operating point.
3. The largest handwritten end-to-end gain arrived in `C3`.
4. The dominant `C3` gains remain consistent with the matmul-heavy stages, especially `score` and `output`.

## What This Does Not Support Yet

- a broad claim over many `N` values
- a strong statement about serial scaling quality on shared hardware
- any conclusion that depends on exploratory small-`N` campaigns that were not rerun into `results/raw-results/`
