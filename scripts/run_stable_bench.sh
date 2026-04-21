#!/usr/bin/env sh
set -eu

usage() {
    cat <<'EOF' >&2
Usage:
  scripts/run_stable_bench.sh <mode> <N> <threads> <runs> <warmup>
  scripts/run_stable_bench.sh <mode> <N> <threads> <runs> <warmup> --csv-new <csv_path>
  scripts/run_stable_bench.sh <mode> <N> <threads> <runs> <warmup> --csv-append <csv_path>

Examples:
  # Start a fresh serial campaign
  scripts/run_stable_bench.sh serial 256 1 10 2 --csv-new results/serial_sweep.csv

  # Append another row to the same campaign
  scripts/run_stable_bench.sh omp_naive 512 4 10 2 --csv-append results/serial_sweep.csv
EOF
    exit 1
}

if [ "$#" -ne 5 ] && [ "$#" -ne 7 ]; then
    usage
fi

MODE="$1"
N="$2"
THREADS="$3"
RUNS="$4"
WARMUP="$5"
CSV_PATH=""
CSV_MODE="none"
PROJECT_ROOT="$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)"

if [ "$#" -eq 7 ]; then
    case "$6" in
        --csv-new)
            CSV_MODE="new"
            CSV_PATH="$7"
            ;;
        --csv-append)
            CSV_MODE="append"
            CSV_PATH="$7"
            ;;
        *)
            usage
            ;;
    esac
fi

export OMP_PROC_BIND=close
export OMP_PLACES=cores

if [ "$CSV_MODE" = "new" ]; then
    rm -f -- "$CSV_PATH"
elif [ "$CSV_MODE" = "append" ]; then
    if [ ! -f "$CSV_PATH" ]; then
        echo "append requested but CSV file does not exist: $CSV_PATH" >&2
        exit 1
    fi
fi

if [ "$CSV_MODE" != "none" ]; then
    "$PROJECT_ROOT/attention_main" \
        --mode "$MODE" \
        --N "$N" \
        --D 128 \
        --DK 128 \
        --DV 128 \
        --threads "$THREADS" \
        --runs "$RUNS" \
        --warmup "$WARMUP" \
        --csv "$CSV_PATH"
else
    "$PROJECT_ROOT/attention_main" \
        --mode "$MODE" \
        --N "$N" \
        --D 128 \
        --DK 128 \
        --DV 128 \
        --threads "$THREADS" \
        --runs "$RUNS" \
        --warmup "$WARMUP"
fi
