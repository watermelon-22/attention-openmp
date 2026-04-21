#!/usr/bin/env sh
set -eu

usage() {
    cat <<'EOF' >&2
Usage:
  scripts/perf_main_working_point.sh omp_naive
  scripts/perf_main_working_point.sh omp_opt

Runs a single reproducible perf stat command at the main working point:
  N=1024, D=DK=DV=128, threads=4, runs=20, warmup=2

Notes:
  - omp_opt uses --tile-size 32
  - for BLAS comparisons, use --threads together with OPENBLAS_NUM_THREADS explicitly
  - this script does not launch long campaign sweeps; it runs one perf stat command
EOF
    exit 1
}

if [ "$#" -ne 1 ]; then
    usage
fi

MODE="$1"
PROJECT_ROOT="$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)"

export OMP_PROC_BIND=close
export OMP_PLACES=cores

case "$MODE" in
    omp_naive)
        exec perf stat \
            -e instructions,cycles,cache-misses,L1-dcache-load-misses,LLC-load-misses \
            "$PROJECT_ROOT/attention_main" \
            --mode omp_naive \
            --N 1024 --D 128 --DK 128 --DV 128 \
            --threads 4 \
            --runs 20 --warmup 2
        ;;
    omp_opt)
        exec perf stat \
            -e instructions,cycles,cache-misses,L1-dcache-load-misses,LLC-load-misses \
            "$PROJECT_ROOT/attention_main" \
            --mode omp_opt \
            --N 1024 --D 128 --DK 128 --DV 128 \
            --threads 4 \
            --tile-size 32 \
            --runs 20 --warmup 2
        ;;
    *)
        usage
        ;;
esac
