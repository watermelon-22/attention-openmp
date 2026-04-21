#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_OPENMP)
#include <omp.h>
#else
static void omp_set_num_threads(int num_threads) {
    (void)num_threads;
}
#endif

#include "attention.h"
#include "benchmark.h"
#include "tensor.h"
#include "verify.h"

static void print_usage(const char *prog) {
    fprintf(stderr,
            "Usage: %s [--verify] [--mode serial|omp_naive|omp_opt|blas_score_output] [--N value] [--D value] [--DK value] [--DV value]\n"
            "          [--tile-size value] [--threads value] [--runs value] [--warmup value] [--csv path]\n",
            prog);
}

static int parse_size_arg(const char *text, size_t *out) {
    char *end = NULL;
    unsigned long value;

    if (text == NULL || out == NULL) {
        return ATTN_FAILURE;
    }

    value = strtoul(text, &end, 10);
    if (*text == '\0' || end == NULL || *end != '\0' || value == 0UL) {
        return ATTN_FAILURE;
    }

    *out = (size_t)value;
    return ATTN_SUCCESS;
}

static int parse_int_arg(const char *text, int allow_zero, int *out) {
    char *end = NULL;
    long value;

    if (text == NULL || out == NULL) {
        return ATTN_FAILURE;
    }

    value = strtol(text, &end, 10);
    if (*text == '\0' || end == NULL || *end != '\0') {
        return ATTN_FAILURE;
    }

    if ((!allow_zero && value <= 0L) || (allow_zero && value < 0L)) {
        return ATTN_FAILURE;
    }

    *out = (int)value;
    return ATTN_SUCCESS;
}

static int initialize_benchmark_inputs(
    tensor_t *x,
    tensor_t *wq,
    tensor_t *wk,
    tensor_t *wv
) {
    if (tensor_fill_random(x, 1U) != ATTN_SUCCESS ||
        tensor_fill_random(wq, 2U) != ATTN_SUCCESS ||
        tensor_fill_random(wk, 3U) != ATTN_SUCCESS ||
        tensor_fill_random(wv, 4U) != ATTN_SUCCESS) {
        return ATTN_FAILURE;
    }

    return ATTN_SUCCESS;
}

static void print_timing_summary(
    const char *mode_name,
    const attention_config_t *cfg,
    int threads,
    int runs,
    int warmup_runs,
    const timing_result_t *result
) {
    printf("Mode: %s\n", mode_name);
    printf("Config: N=%zu D=%zu DK=%zu DV=%zu tile_size=%zu\n",
           cfg->N, cfg->D, cfg->DK, cfg->DV, cfg->tile_size);
    printf("Runs: measured=%d warmup=%d threads=%d\n", runs, warmup_runs, threads);
    puts("Timing (seconds, average over measured runs):");
    printf("  Q projection : %.9f\n", result->q_time);
    printf("  K projection : %.9f\n", result->k_time);
    printf("  V projection : %.9f\n", result->v_time);
    printf("  Score matmul : %.9f\n", result->score_time);
    printf("  Softmax      : %.9f\n", result->softmax_time);
    printf("  Output matmul: %.9f\n", result->output_time);
    printf("  Avg total    : %.9f\n", result->total_time);
    printf("  Median total : %.9f\n", result->median_total_time);
    printf("  Min total    : %.9f\n", result->min_total_time);
    printf("  Max total    : %.9f\n", result->max_total_time);
    printf("  Stddev total : %.9f\n", result->stddev_total_time);
    if (strcmp(mode_name, "serial") != 0) {
        puts("Note: official crunchy3 OpenMP runs should set OMP_PROC_BIND=close and OMP_PLACES=cores.");
    }
}

typedef int (*benchmark_fn_t)(
    const attention_config_t *cfg,
    const tensor_t *x,
    const tensor_t *wq,
    const tensor_t *wk,
    const tensor_t *wv,
    attention_buffers_t *buf,
    tensor_t *out,
    int warmup_runs,
    int runs,
    timing_result_t *result
);

static void configure_omp_threads(int threads) {
    if (threads > 0) {
        omp_set_num_threads(threads);
    }
}

static int run_benchmark_mode(
    const char *mode_name,
    benchmark_fn_t benchmark_fn,
    const attention_config_t *cfg,
    int threads,
    int runs,
    int warmup_runs,
    const char *csv_path
) {
    attention_buffers_t buf;
    tensor_t *x = NULL;
    tensor_t *wq = NULL;
    tensor_t *wk = NULL;
    tensor_t *wv = NULL;
    tensor_t *out = NULL;
    timing_result_t result;
    int status = ATTN_FAILURE;
    int benchmark_status;

    buf.Q = NULL;
    buf.K = NULL;
    buf.V = NULL;
    buf.S = NULL;
    buf.P = NULL;

    x = tensor_create(cfg->N, cfg->D);
    wq = tensor_create(cfg->D, cfg->DK);
    wk = tensor_create(cfg->D, cfg->DK);
    wv = tensor_create(cfg->D, cfg->DV);
    out = tensor_create(cfg->N, cfg->DV);
    if (x == NULL || wq == NULL || wk == NULL || wv == NULL || out == NULL) {
        fprintf(stderr, "allocation failed for benchmark inputs\n");
        goto cleanup;
    }

    if (initialize_benchmark_inputs(x, wq, wk, wv) != ATTN_SUCCESS) {
        fprintf(stderr, "failed to initialize benchmark inputs\n");
        goto cleanup;
    }

    if (attention_alloc_buffers(cfg, &buf) != ATTN_SUCCESS) {
        fprintf(stderr, "attention_alloc_buffers failed\n");
        goto cleanup;
    }

    benchmark_status = benchmark_fn(cfg, x, wq, wk, wv, &buf, out, warmup_runs, runs, &result);
    if (benchmark_status == ATTN_UNIMPLEMENTED) {
        fprintf(stderr, "%s benchmark is not implemented yet\n", mode_name);
        goto cleanup;
    }
    if (benchmark_status != ATTN_SUCCESS) {
        fprintf(stderr, "%s benchmark failed\n", mode_name);
        goto cleanup;
    }

    print_timing_summary(mode_name, cfg, threads, runs, warmup_runs, &result);

    if (csv_path != NULL) {
        if (write_result_csv(csv_path, mode_name, cfg, threads, runs, warmup_runs, &result) != ATTN_SUCCESS) {
            fprintf(stderr, "failed to write CSV: %s\n", csv_path);
            goto cleanup;
        }
        printf("CSV written to %s\n", csv_path);
    }

    status = ATTN_SUCCESS;

cleanup:
    attention_free_buffers(&buf);
    tensor_free(x);
    tensor_free(wq);
    tensor_free(wk);
    tensor_free(wv);
    tensor_free(out);
    return status;
}

static int run_serial_mode(
    const attention_config_t *cfg,
    int threads,
    int runs,
    int warmup_runs,
    const char *csv_path
) {
    if (threads != 1) {
        fprintf(stderr, "serial mode ignores --threads=%d and records threads=1\n", threads);
    }

    return run_benchmark_mode("serial", benchmark_serial, cfg, 1, runs, warmup_runs, csv_path);
}

static int run_omp_naive_mode(
    const attention_config_t *cfg,
    int threads,
    int runs,
    int warmup_runs,
    const char *csv_path
) {
    configure_omp_threads(threads);
    return run_benchmark_mode("omp_naive", benchmark_omp_naive, cfg, threads, runs, warmup_runs, csv_path);
}

static int run_omp_opt_mode(
    const attention_config_t *cfg,
    int threads,
    int runs,
    int warmup_runs,
    const char *csv_path
) {
    configure_omp_threads(threads);
    return run_benchmark_mode("omp_opt", benchmark_omp_opt, cfg, threads, runs, warmup_runs, csv_path);
}

extern void openblas_set_num_threads(int num_threads);

static int run_blas_score_output_mode(
    const attention_config_t *cfg,
    int threads,
    int runs,
    int warmup_runs,
    const char *csv_path
) {
    if (threads > 0) {
        openblas_set_num_threads(threads);
    }

    return run_benchmark_mode("blas_score_output",
                              benchmark_blas_score_output,
                              cfg,
                              threads,
                              runs,
                              warmup_runs,
                              csv_path);
}

int main(int argc, char **argv) {
    attention_config_t cfg;
    const char *mode = NULL;
    const char *csv_path = NULL;
    int do_verify = 0;
    int threads = 1;
    int runs = 5;
    int warmup_runs = 1;
    int i;

    cfg.N = 64U;
    cfg.D = 64U;
    cfg.DK = 64U;
    cfg.DV = 64U;
    cfg.tile_size = 32U;

    for (i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--verify") == 0) {
            do_verify = 1;
        } else if (strcmp(argv[i], "--mode") == 0) {
            if (i + 1 >= argc) {
                print_usage(argv[0]);
                return 1;
            }
            mode = argv[++i];
        } else if (strcmp(argv[i], "--N") == 0) {
            if (i + 1 >= argc || parse_size_arg(argv[++i], &cfg.N) != ATTN_SUCCESS) {
                print_usage(argv[0]);
                return 1;
            }
        } else if (strcmp(argv[i], "--D") == 0) {
            if (i + 1 >= argc || parse_size_arg(argv[++i], &cfg.D) != ATTN_SUCCESS) {
                print_usage(argv[0]);
                return 1;
            }
        } else if (strcmp(argv[i], "--DK") == 0) {
            if (i + 1 >= argc || parse_size_arg(argv[++i], &cfg.DK) != ATTN_SUCCESS) {
                print_usage(argv[0]);
                return 1;
            }
        } else if (strcmp(argv[i], "--DV") == 0) {
            if (i + 1 >= argc || parse_size_arg(argv[++i], &cfg.DV) != ATTN_SUCCESS) {
                print_usage(argv[0]);
                return 1;
            }
        } else if (strcmp(argv[i], "--tile-size") == 0) {
            if (i + 1 >= argc || parse_size_arg(argv[++i], &cfg.tile_size) != ATTN_SUCCESS) {
                print_usage(argv[0]);
                return 1;
            }
        } else if (strcmp(argv[i], "--threads") == 0) {
            if (i + 1 >= argc || parse_int_arg(argv[++i], 0, &threads) != ATTN_SUCCESS) {
                print_usage(argv[0]);
                return 1;
            }
        } else if (strcmp(argv[i], "--runs") == 0) {
            if (i + 1 >= argc || parse_int_arg(argv[++i], 0, &runs) != ATTN_SUCCESS) {
                print_usage(argv[0]);
                return 1;
            }
        } else if (strcmp(argv[i], "--warmup") == 0) {
            if (i + 1 >= argc || parse_int_arg(argv[++i], 1, &warmup_runs) != ATTN_SUCCESS) {
                print_usage(argv[0]);
                return 1;
            }
        } else if (strcmp(argv[i], "--csv") == 0) {
            if (i + 1 >= argc) {
                print_usage(argv[0]);
                return 1;
            }
            csv_path = argv[++i];
        } else {
            print_usage(argv[0]);
            return 1;
        }
    }

    if (do_verify) {
        int status = run_small_correctness_suite();
        if (status != ATTN_SUCCESS) {
            fprintf(stderr, "verification failed\n");
            return 1;
        }
        puts("verification passed");
        if (mode == NULL) {
            return 0;
        }
    }

    if (mode != NULL) {
        if (strcmp(mode, "serial") == 0) {
            return run_serial_mode(&cfg, threads, runs, warmup_runs, csv_path) == ATTN_SUCCESS ? 0 : 1;
        }
        if (strcmp(mode, "omp_naive") == 0) {
            return run_omp_naive_mode(&cfg, threads, runs, warmup_runs, csv_path) == ATTN_SUCCESS ? 0 : 1;
        }
        if (strcmp(mode, "omp_opt") == 0) {
            return run_omp_opt_mode(&cfg, threads, runs, warmup_runs, csv_path) == ATTN_SUCCESS ? 0 : 1;
        }
        if (strcmp(mode, "blas_score_output") == 0) {
            return run_blas_score_output_mode(&cfg, threads, runs, warmup_runs, csv_path) == ATTN_SUCCESS ? 0 : 1;
        }
        fprintf(stderr, "unsupported mode: %s\n", mode);
        return 1;
    }

    print_usage(argv[0]);
    return 0;
}
