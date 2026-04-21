# Main Working-Point Comparison

This table packages the authoritative main working-point rerun for the project.

Operating point:

- `N=1024`
- `D=DK=DV=128`
- `runs=20`
- `warmup=2`
- pinned `crunchy3` policy:
  - `OMP_PROC_BIND=close`
  - `OMP_PLACES=cores`

## Most Stable Main-Point Rows

| version | threads | tile_size | total median (s) | score (s) | softmax (s) | output (s) | trust |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `omp_naive` | 4 | 32 | 0.219516136 | 0.078946270 | 0.008039688 | 0.097057992 | trusted |
| `C2` | 4 | 32 | 0.209129608 | 0.093227399 | 0.008846811 | 0.079199393 | trusted |
| `C3` | 4 | 32 | 0.062799158 | 0.039247230 | 0.007226835 | 0.026689444 | trusted |

## Included With Caveat

| version | threads | tile_size | total median (s) | score (s) | softmax (s) | output (s) | trust |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `serial` | 1 | 32 | 0.756204365 | 0.452716579 | 0.028857101 | 0.484230040 | usable but noisy |
| `C1` | 4 | 32 | 0.376970971 | 0.577661803 | 0.042667914 | 0.517880481 | usable but noisy |
| `blas_score_output` | 4 | 32 | 0.165116299 | 0.061570600 | 0.043409169 | 0.025754694 | usable but noisy |

## Notes

- `serial`, `C1`, and `blas_score_output` are separated because the authoritative raw rerun showed visibly larger `max_total_time` / `stddev_total_time` outliers for those rows.
- `blas_score_output` is a focused baseline:
  - BLAS-backed:
    - `score = Q * K^T`
    - `output = P * V`
  - not BLAS-backed:
    - `Q/K/V` projections
    - softmax
- The current strongest end-to-end handwritten result at this operating point is `C3`.
- Among the stable handwritten rows, the authoritative rerun places `C2` slightly ahead of `omp_naive` by `median_total_time`.
