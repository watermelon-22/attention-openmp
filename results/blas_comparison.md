# BLAS Comparison

This table compares the focused BLAS baseline against representative handwritten variants at the main working point.

Operating point:

- `N=1024`
- `D=DK=DV=128`
- `threads=4`
- `tile_size=32`
- `runs=20`
- `warmup=2`

## BLAS Scope

The current BLAS mode is intentionally narrow:

- BLAS-backed:
  - `score = Q * K^T`
  - `output = P * V`
- original implementation path retained for:
  - `Q/K/V` projections
  - softmax

This makes it a good comparison baseline for the dominant GEMM-like kernels without turning the whole project into a BLAS rewrite.

## Main Comparison Table

| version | total median (s) | score (s) | softmax (s) | output (s) | reading |
| --- | ---: | ---: | ---: | ---: | --- |
| `omp_naive` | 0.219516136 | 0.078946270 | 0.008039688 | 0.097057992 | stable coarse OpenMP baseline |
| `C2` | 0.209129608 | 0.093227399 | 0.008846811 | 0.079199393 | strongest non-SIMD handwritten median before `C3` |
| `C3` | 0.062799158 | 0.039247230 | 0.007226835 | 0.026689444 | strongest handwritten optimized path in the authoritative rerun |
| `blas_score_output` | 0.165116299 | 0.061570600 | 0.043409169 | 0.025754694 | BLAS reduces `score` and `output`, beats `omp_naive` and `C2` on median total, but leaves non-BLAS work exposed |

## Interpretation

- BLAS is very strong on `score` and `output`, but `C3` still wins end-to-end at this operating point.
- Because `Q/K/V` and softmax remain on the original path, BLAS total time should not be interpreted as a full-library attention result.
- The authoritative BLAS row still shows notable outlier noise in `max_total_time` / `stddev_total_time`, so it is best read as a focused stage-level baseline with caveats.

## Evidence Note

- this table now matches the authoritative raw rerun file `results/raw-results/main_working_point_blas.csv`
- `blas_score_output` remains a partial-library baseline, not a full BLAS attention implementation
