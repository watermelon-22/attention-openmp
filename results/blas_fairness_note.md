# BLAS Fairness Note

This note documents exactly what the current BLAS comparison path does.

## Mode Name

- `blas_score_output`

## BLAS-Backed Stages

The BLAS comparison path uses `cblas_sgemm` for:

- `score = Q * K^T`
- `output = P * V`

## Stages That Remain Handwritten / Existing Path

The BLAS comparison path does **not** replace the entire attention pipeline.

These stages remain on the existing non-BLAS path:

- `Q = X * WQ`
- `K = X * WK`
- `V = X * WV`
- row-wise probability path / softmax

In the current benchmark implementation, that means:

- `Q/K/V` projections use the serial projection helpers
- probability computation uses the serial probability helper

## Thread Setting

The current main program sets OpenBLAS threads through the `--threads` argument:

- in `blas_score_output` mode, `attention_main` calls `openblas_set_num_threads(threads)`

This means the BLAS path uses the requested thread count for OpenBLAS itself.

## Reproducibility Note

For clarity during official runs, use both of the following:

- pass `--threads <N>` to `attention_main`
- set `OPENBLAS_NUM_THREADS=<N>` in the shell as an explicit matching note

This does not change the intended benchmark design; it simply makes the library-thread setting visible from the shell side as well.

## Interpretation Limit

Because only `score` and `output` are BLAS-backed, this mode should be interpreted as:

- a focused stage-level baseline for the dominant GEMM-like kernels

and not as:

- a full BLAS rewrite of the attention pipeline
