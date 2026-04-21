# Raw Results Lock Status

This directory contains the **authoritative raw benchmark files copied directly from `crunchy3`**.

## Current Status

The minimal final-report rerun campaign has been executed on `crunchy3`, and the resulting raw CSV files are now present locally in this directory.

Generation path:

- remote command:
  - `scripts/run_final_report_rerun.sh all`
- remote location:
  - `~/attention-openmp/results/raw-results/`
- local evidence lock:
  - these files were copied back into this repository without hand-editing

## Intended Use

These files are the locked raw layer for the final report main-working-point analysis.

Policy:

- preserve remote filenames
- do not hand-edit raw CSV files
- keep packaged summaries in `results/`, not in `results/raw-results/`

## Authoritative Raw Files Present

The authoritative rerun campaign produced exactly these files:

- `main_working_point_serial.csv`
- `main_working_point_omp_naive.csv`
- `main_working_point_c1.csv`
- `main_working_point_c2.csv`
- `main_working_point_c3.csv`
- `main_working_point_blas.csv`
- `tile_sensitivity_tile16.csv`
- `tile_sensitivity_tile32.csv`
- `tile_sensitivity_tile64.csv`

No exploratory small-`N` reruns are included in this raw layer.

## How C1/C2/C3 Are Handled

- `C3` uses the current checked-in `omp_opt` implementation.
- `C2` is rebuilt from the current `omp_opt` source by removing `#pragma omp simd` lines.
- `C1` is rebuilt from that `C2` source by restoring the probability path to `attention_probs_omp_naive(...)`.

This keeps the rerun campaign small while still regenerating the specific ablation stages needed for the final report.

Important labeling note:

- the authoritative identity of `C1`, `C2`, and `C3` in this rerun plan is the **filename** and the binary variant used to generate it
- inside the CSV row, `version_name` will still be `omp_opt` for those three files, because the benchmark interface itself is unchanged

## Next Step

1. keep derived summaries and figures aligned to this raw layer
2. decide whether the noisier `serial`, `C1`, and `BLAS` rows stay in the headline table or move to a caveated appendix
3. only rerun again if the final report needs broader cross-size evidence
