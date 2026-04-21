#!/usr/bin/env sh
set -eu

cat <<'EOF' >&2
scripts/run_bench.sh is deprecated and is not the authoritative benchmark entry point.

Use scripts/run_stable_bench.sh instead.

Examples:
  scripts/run_stable_bench.sh serial 256 1 10 2 --csv-new results/sweep.csv
  scripts/run_stable_bench.sh omp_naive 256 4 10 2 --csv-append results/sweep.csv
EOF

exit 1
