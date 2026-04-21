#!/usr/bin/env sh
set -eu

cat <<'EOF'
scripts/perf_examples.sh is reference-only and is not the authoritative benchmark runner.

Canonical benchmark entry point:
  scripts/run_stable_bench.sh

Canonical main-working-point perf helper:
  scripts/perf_main_working_point.sh

Example current commands for a CIMS Linux machine:

  scripts/run_stable_bench.sh serial 256 1 10 2 --csv-new results/perf_serial.csv
  scripts/run_stable_bench.sh omp_naive 256 4 10 2 --csv-append results/perf_serial.csv

Example perf usage with the current binary interface:

  export OMP_PROC_BIND=close
  export OMP_PLACES=cores
  perf stat ./attention_main --mode omp_naive --N 512 --D 128 --DK 128 --DV 128 --threads 4 --runs 10 --warmup 2

For the final main working point:

  scripts/perf_main_working_point.sh omp_naive
  scripts/perf_main_working_point.sh omp_opt
EOF
