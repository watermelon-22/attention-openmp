#include <errno.h>
#include <math.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>

#if defined(_OPENMP)
#include <omp.h>
#else
#define _POSIX_C_SOURCE 200809L
#include <time.h>
static double omp_get_wtime(void) {
    struct timespec ts;

    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0.0;
    }

    return (double)ts.tv_sec + (double)ts.tv_nsec / 1000000000.0;
}
#endif

#include "attention.h"
#include "attention_internal.h"
#include "benchmark.h"
#include "matmul.h"
#include "softmax.h"

static const char BENCHMARK_CSV_HEADER[] =
    "version_name,N,D,DK,DV,tile_size,threads,runs,warmup_runs,"
    "q_time,k_time,v_time,score_time,softmax_time,output_time,total_time,"
    "median_total_time,min_total_time,max_total_time,stddev_total_time";

static int tensor_is_usable(const tensor_t *tensor) {
    return tensor != NULL && tensor->data != NULL && tensor->ld >= tensor->cols;
}

static int attention_config_is_valid(const attention_config_t *cfg) {
    return cfg != NULL &&
           cfg->N > 0U &&
           cfg->D > 0U &&
           cfg->DK > 0U &&
           cfg->DV > 0U &&
           cfg->tile_size > 0U;
}

static int tensor_has_shape(const tensor_t *tensor, size_t rows, size_t cols) {
    return tensor_is_usable(tensor) && tensor->rows == rows && tensor->cols == cols;
}

static int attention_buffers_match_config(const attention_config_t *cfg, const attention_buffers_t *buf) {
    if (!attention_config_is_valid(cfg) || buf == NULL) {
        return 0;
    }

    return tensor_has_shape(buf->Q, cfg->N, cfg->DK) &&
           tensor_has_shape(buf->K, cfg->N, cfg->DK) &&
           tensor_has_shape(buf->V, cfg->N, cfg->DV) &&
           tensor_has_shape(buf->S, cfg->N, cfg->N) &&
           tensor_has_shape(buf->P, cfg->N, cfg->N);
}

static void timing_result_zero(timing_result_t *result) {
    if (result == NULL) {
        return;
    }

    memset(result, 0, sizeof(*result));
}

static void timing_result_accumulate(timing_result_t *dst, const timing_result_t *src) {
    dst->q_time += src->q_time;
    dst->k_time += src->k_time;
    dst->v_time += src->v_time;
    dst->score_time += src->score_time;
    dst->softmax_time += src->softmax_time;
    dst->output_time += src->output_time;
    dst->total_time += src->total_time;
}

static void timing_result_scale(timing_result_t *result, double factor) {
    result->q_time *= factor;
    result->k_time *= factor;
    result->v_time *= factor;
    result->score_time *= factor;
    result->softmax_time *= factor;
    result->output_time *= factor;
    result->total_time *= factor;
}

static int compare_double_values(const void *lhs, const void *rhs) {
    const double left = *(const double *)lhs;
    const double right = *(const double *)rhs;

    if (left < right) {
        return -1;
    }
    if (left > right) {
        return 1;
    }
    return 0;
}

static void timing_result_compute_total_stats(
    timing_result_t *result,
    const double *measured_total_times,
    int runs
) {
    double *sorted_total_times;
    double variance_sum = 0.0;
    int i;

    if (result == NULL || measured_total_times == NULL || runs <= 0) {
        return;
    }

    result->min_total_time = measured_total_times[0];
    result->max_total_time = measured_total_times[0];
    for (i = 0; i < runs; ++i) {
        const double total_time = measured_total_times[i];
        const double diff = total_time - result->total_time;

        if (total_time < result->min_total_time) {
            result->min_total_time = total_time;
        }
        if (total_time > result->max_total_time) {
            result->max_total_time = total_time;
        }
        variance_sum += diff * diff;
    }

    if (runs > 1) {
        result->stddev_total_time = sqrt(variance_sum / (double)(runs - 1));
    }

    sorted_total_times = (double *)malloc((size_t)runs * sizeof(*sorted_total_times));
    if (sorted_total_times == NULL) {
        result->median_total_time = result->total_time;
        return;
    }

    memcpy(sorted_total_times, measured_total_times, (size_t)runs * sizeof(*sorted_total_times));
    qsort(sorted_total_times, (size_t)runs, sizeof(*sorted_total_times), compare_double_values);

    if ((runs % 2) == 0) {
        result->median_total_time =
            0.5 * (sorted_total_times[runs / 2 - 1] + sorted_total_times[runs / 2]);
    } else {
        result->median_total_time = sorted_total_times[runs / 2];
    }

    free(sorted_total_times);
}

typedef int (*benchmark_one_run_fn_t)(
    const attention_config_t *cfg,
    const tensor_t *x,
    const tensor_t *wq,
    const tensor_t *wk,
    const tensor_t *wv,
    attention_buffers_t *buf,
    tensor_t *out,
    timing_result_t *result
);

static int benchmark_collect_runs(
    benchmark_one_run_fn_t one_run_fn,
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
) {
    double *measured_total_times;
    timing_result_t run_result;
    int i;
    int status = ATTN_FAILURE;

    if (one_run_fn == NULL || result == NULL || warmup_runs < 0 || runs <= 0) {
        return ATTN_FAILURE;
    }

    measured_total_times = (double *)malloc((size_t)runs * sizeof(*measured_total_times));
    if (measured_total_times == NULL) {
        return ATTN_FAILURE;
    }

    /* Warmup reduces cold-start effects such as first-touch page allocation and cache warmup. */
    for (i = 0; i < warmup_runs; ++i) {
        if (one_run_fn(cfg, x, wq, wk, wv, buf, out, &run_result) != ATTN_SUCCESS) {
            goto cleanup;
        }
    }

    timing_result_zero(result);
    for (i = 0; i < runs; ++i) {
        if (one_run_fn(cfg, x, wq, wk, wv, buf, out, &run_result) != ATTN_SUCCESS) {
            goto cleanup;
        }
        measured_total_times[i] = run_result.total_time;
        timing_result_accumulate(result, &run_result);
    }

    timing_result_scale(result, 1.0 / (double)runs);
    timing_result_compute_total_stats(result, measured_total_times, runs);
    status = ATTN_SUCCESS;

cleanup:
    free(measured_total_times);
    return status;
}

static int benchmark_serial_one_run(
    const attention_config_t *cfg,
    const tensor_t *x,
    const tensor_t *wq,
    const tensor_t *wk,
    const tensor_t *wv,
    attention_buffers_t *buf,
    tensor_t *out,
    timing_result_t *result
) {
    const float scale = 1.0f / sqrtf((float)cfg->DK);
    double t0;

    timing_result_zero(result);

    t0 = omp_get_wtime();

    /* Keep this stage order in lockstep with the staged helpers in attention_internal.h. */
    result->q_time = omp_get_wtime();
    if (attention_project_q_serial(x, wq, buf->Q) != ATTN_SUCCESS) {
        return ATTN_FAILURE;
    }
    result->q_time = omp_get_wtime() - result->q_time;

    result->k_time = omp_get_wtime();
    if (attention_project_k_serial(x, wk, buf->K) != ATTN_SUCCESS) {
        return ATTN_FAILURE;
    }
    result->k_time = omp_get_wtime() - result->k_time;

    result->v_time = omp_get_wtime();
    if (attention_project_v_serial(x, wv, buf->V) != ATTN_SUCCESS) {
        return ATTN_FAILURE;
    }
    result->v_time = omp_get_wtime() - result->v_time;

    result->score_time = omp_get_wtime();
    if (attention_scores_serial(buf->Q, buf->K, buf->S) != ATTN_SUCCESS) {
        return ATTN_FAILURE;
    }
    result->score_time = omp_get_wtime() - result->score_time;

    result->softmax_time = omp_get_wtime();
    if (attention_probs_serial(buf->S, buf->P, scale) != ATTN_SUCCESS) {
        return ATTN_FAILURE;
    }
    result->softmax_time = omp_get_wtime() - result->softmax_time;

    result->output_time = omp_get_wtime();
    if (attention_output_serial(buf->P, buf->V, out) != ATTN_SUCCESS) {
        return ATTN_FAILURE;
    }
    result->output_time = omp_get_wtime() - result->output_time;

    result->total_time = omp_get_wtime() - t0;
    return ATTN_SUCCESS;
}

static int benchmark_omp_naive_one_run(
    const attention_config_t *cfg,
    const tensor_t *x,
    const tensor_t *wq,
    const tensor_t *wk,
    const tensor_t *wv,
    attention_buffers_t *buf,
    tensor_t *out,
    timing_result_t *result
) {
    const float scale = 1.0f / sqrtf((float)cfg->DK);
    double t0;

    timing_result_zero(result);

    t0 = omp_get_wtime();

    /* Keep this stage order in lockstep with the staged helpers in attention_internal.h. */
    result->q_time = omp_get_wtime();
    if (attention_project_q_omp_naive(x, wq, buf->Q) != ATTN_SUCCESS) {
        return ATTN_FAILURE;
    }
    result->q_time = omp_get_wtime() - result->q_time;

    result->k_time = omp_get_wtime();
    if (attention_project_k_omp_naive(x, wk, buf->K) != ATTN_SUCCESS) {
        return ATTN_FAILURE;
    }
    result->k_time = omp_get_wtime() - result->k_time;

    result->v_time = omp_get_wtime();
    if (attention_project_v_omp_naive(x, wv, buf->V) != ATTN_SUCCESS) {
        return ATTN_FAILURE;
    }
    result->v_time = omp_get_wtime() - result->v_time;

    result->score_time = omp_get_wtime();
    if (attention_scores_omp_naive(buf->Q, buf->K, buf->S) != ATTN_SUCCESS) {
        return ATTN_FAILURE;
    }
    result->score_time = omp_get_wtime() - result->score_time;

    result->softmax_time = omp_get_wtime();
    if (attention_probs_omp_naive(buf->S, buf->P, scale) != ATTN_SUCCESS) {
        return ATTN_FAILURE;
    }
    result->softmax_time = omp_get_wtime() - result->softmax_time;

    result->output_time = omp_get_wtime();
    if (attention_output_omp_naive(buf->P, buf->V, out) != ATTN_SUCCESS) {
        return ATTN_FAILURE;
    }
    result->output_time = omp_get_wtime() - result->output_time;

    result->total_time = omp_get_wtime() - t0;
    return ATTN_SUCCESS;
}

static int benchmark_omp_opt_one_run(
    const attention_config_t *cfg,
    const tensor_t *x,
    const tensor_t *wq,
    const tensor_t *wk,
    const tensor_t *wv,
    attention_buffers_t *buf,
    tensor_t *out,
    timing_result_t *result
) {
    const float scale = 1.0f / sqrtf((float)cfg->DK);
    double t0;

    timing_result_zero(result);

    t0 = omp_get_wtime();

    /* Keep this stage order in lockstep with the staged helpers in attention_internal.h. */
    result->q_time = omp_get_wtime();
    if (attention_project_q_omp_opt(cfg, x, wq, buf->Q) != ATTN_SUCCESS) {
        return ATTN_FAILURE;
    }
    result->q_time = omp_get_wtime() - result->q_time;

    result->k_time = omp_get_wtime();
    if (attention_project_k_omp_opt(cfg, x, wk, buf->K) != ATTN_SUCCESS) {
        return ATTN_FAILURE;
    }
    result->k_time = omp_get_wtime() - result->k_time;

    result->v_time = omp_get_wtime();
    if (attention_project_v_omp_opt(cfg, x, wv, buf->V) != ATTN_SUCCESS) {
        return ATTN_FAILURE;
    }
    result->v_time = omp_get_wtime() - result->v_time;

    result->score_time = omp_get_wtime();
    if (attention_scores_omp_opt(cfg, buf->Q, buf->K, buf->S) != ATTN_SUCCESS) {
        return ATTN_FAILURE;
    }
    result->score_time = omp_get_wtime() - result->score_time;

    result->softmax_time = omp_get_wtime();
    if (attention_probs_omp_opt(buf->S, buf->P, scale) != ATTN_SUCCESS) {
        return ATTN_FAILURE;
    }
    result->softmax_time = omp_get_wtime() - result->softmax_time;

    result->output_time = omp_get_wtime();
    if (attention_output_omp_opt(cfg, buf->P, buf->V, out) != ATTN_SUCCESS) {
        return ATTN_FAILURE;
    }
    result->output_time = omp_get_wtime() - result->output_time;

    result->total_time = omp_get_wtime() - t0;
    return ATTN_SUCCESS;
}

static int benchmark_blas_score_output_one_run(
    const attention_config_t *cfg,
    const tensor_t *x,
    const tensor_t *wq,
    const tensor_t *wk,
    const tensor_t *wv,
    attention_buffers_t *buf,
    tensor_t *out,
    timing_result_t *result
) {
    const float scale = 1.0f / sqrtf((float)cfg->DK);
    double t0;

    timing_result_zero(result);

    t0 = omp_get_wtime();

    result->q_time = omp_get_wtime();
    if (attention_project_q_serial(x, wq, buf->Q) != ATTN_SUCCESS) {
        return ATTN_FAILURE;
    }
    result->q_time = omp_get_wtime() - result->q_time;

    result->k_time = omp_get_wtime();
    if (attention_project_k_serial(x, wk, buf->K) != ATTN_SUCCESS) {
        return ATTN_FAILURE;
    }
    result->k_time = omp_get_wtime() - result->k_time;

    result->v_time = omp_get_wtime();
    if (attention_project_v_serial(x, wv, buf->V) != ATTN_SUCCESS) {
        return ATTN_FAILURE;
    }
    result->v_time = omp_get_wtime() - result->v_time;

    result->score_time = omp_get_wtime();
    if (matmul_nt_blas(buf->Q, buf->K, buf->S) != ATTN_SUCCESS) {
        return ATTN_FAILURE;
    }
    result->score_time = omp_get_wtime() - result->score_time;

    result->softmax_time = omp_get_wtime();
    if (attention_probs_serial(buf->S, buf->P, scale) != ATTN_SUCCESS) {
        return ATTN_FAILURE;
    }
    result->softmax_time = omp_get_wtime() - result->softmax_time;

    result->output_time = omp_get_wtime();
    if (matmul_nn_blas(buf->P, buf->V, out) != ATTN_SUCCESS) {
        return ATTN_FAILURE;
    }
    result->output_time = omp_get_wtime() - result->output_time;

    result->total_time = omp_get_wtime() - t0;
    return ATTN_SUCCESS;
}

double wall_time_seconds(void) {
    return omp_get_wtime();
}

int benchmark_serial(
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
) {
    if (!attention_config_is_valid(cfg) ||
        !tensor_has_shape(x, cfg->N, cfg->D) ||
        !tensor_has_shape(wq, cfg->D, cfg->DK) ||
        !tensor_has_shape(wk, cfg->D, cfg->DK) ||
        !tensor_has_shape(wv, cfg->D, cfg->DV) ||
        !attention_buffers_match_config(cfg, buf) ||
        !tensor_has_shape(out, cfg->N, cfg->DV) ||
        result == NULL ||
        warmup_runs < 0 ||
        runs <= 0) {
        return ATTN_FAILURE;
    }

    return benchmark_collect_runs(
        benchmark_serial_one_run,
        cfg,
        x,
        wq,
        wk,
        wv,
        buf,
        out,
        warmup_runs,
        runs,
        result
    );
}

int benchmark_omp_naive(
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
) {
    if (!attention_config_is_valid(cfg) ||
        !tensor_has_shape(x, cfg->N, cfg->D) ||
        !tensor_has_shape(wq, cfg->D, cfg->DK) ||
        !tensor_has_shape(wk, cfg->D, cfg->DK) ||
        !tensor_has_shape(wv, cfg->D, cfg->DV) ||
        !attention_buffers_match_config(cfg, buf) ||
        !tensor_has_shape(out, cfg->N, cfg->DV) ||
        result == NULL ||
        warmup_runs < 0 ||
        runs <= 0) {
        return ATTN_FAILURE;
    }

    return benchmark_collect_runs(
        benchmark_omp_naive_one_run,
        cfg,
        x,
        wq,
        wk,
        wv,
        buf,
        out,
        warmup_runs,
        runs,
        result
    );
}

int benchmark_omp_opt(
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
) {
    if (!attention_config_is_valid(cfg) ||
        !tensor_has_shape(x, cfg->N, cfg->D) ||
        !tensor_has_shape(wq, cfg->D, cfg->DK) ||
        !tensor_has_shape(wk, cfg->D, cfg->DK) ||
        !tensor_has_shape(wv, cfg->D, cfg->DV) ||
        !attention_buffers_match_config(cfg, buf) ||
        !tensor_has_shape(out, cfg->N, cfg->DV) ||
        result == NULL ||
        warmup_runs < 0 ||
        runs <= 0) {
        return ATTN_FAILURE;
    }

    return benchmark_collect_runs(
        benchmark_omp_opt_one_run,
        cfg,
        x,
        wq,
        wk,
        wv,
        buf,
        out,
        warmup_runs,
        runs,
        result
    );
}

int benchmark_blas_score_output(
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
) {
    if (!attention_config_is_valid(cfg) ||
        !tensor_has_shape(x, cfg->N, cfg->D) ||
        !tensor_has_shape(wq, cfg->D, cfg->DK) ||
        !tensor_has_shape(wk, cfg->D, cfg->DK) ||
        !tensor_has_shape(wv, cfg->D, cfg->DV) ||
        !attention_buffers_match_config(cfg, buf) ||
        !tensor_has_shape(out, cfg->N, cfg->DV) ||
        result == NULL ||
        warmup_runs < 0 ||
        runs <= 0) {
        return ATTN_FAILURE;
    }

    return benchmark_collect_runs(
        benchmark_blas_score_output_one_run,
        cfg,
        x,
        wq,
        wk,
        wv,
        buf,
        out,
        warmup_runs,
        runs,
        result
    );
}

int write_result_csv(
    const char *filename,
    const char *version_name,
    const attention_config_t *cfg,
    int threads,
    int runs,
    int warmup_runs,
    const timing_result_t *result
) {
    FILE *fp;
    char header_line[512];
    int file_exists = 0;
    int append_mode = 0;

    if (filename == NULL || version_name == NULL || !attention_config_is_valid(cfg) ||
        result == NULL || threads < 0 || runs <= 0 || warmup_runs < 0) {
        return ATTN_FAILURE;
    }

    fp = fopen(filename, "r");
    if (fp != NULL) {
        file_exists = 1;
    } else if (errno != ENOENT) {
        return ATTN_FAILURE;
    }

    if (file_exists) {
        if (fgets(header_line, (int)sizeof(header_line), fp) == NULL) {
            if (ferror(fp) != 0) {
                fclose(fp);
                return ATTN_FAILURE;
            }
        } else {
            size_t header_len = strcspn(header_line, "\r\n");
            header_line[header_len] = '\0';
            if (strcmp(header_line, BENCHMARK_CSV_HEADER) != 0) {
                fprintf(stderr,
                        "CSV schema mismatch for %s\n"
                        "  expected: %s\n"
                        "  found   : %s\n",
                        filename,
                        BENCHMARK_CSV_HEADER,
                        header_line);
                fclose(fp);
                return ATTN_FAILURE;
            }
            append_mode = 1;
        }
        fclose(fp);
    }

    fp = fopen(filename, append_mode ? "a" : "w");
    if (fp == NULL) {
        return ATTN_FAILURE;
    }

    if (!append_mode) {
        if (fprintf(fp, "%s\n", BENCHMARK_CSV_HEADER) < 0) {
            fclose(fp);
            return ATTN_FAILURE;
        }
    }

    if (fprintf(fp,
                "%s,%zu,%zu,%zu,%zu,%zu,%d,%d,%d,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f\n",
                version_name,
                cfg->N,
                cfg->D,
                cfg->DK,
                cfg->DV,
                cfg->tile_size,
                threads,
                runs,
                warmup_runs,
                result->q_time,
                result->k_time,
                result->v_time,
                result->score_time,
                result->softmax_time,
                result->output_time,
                result->total_time,
                result->median_total_time,
                result->min_total_time,
                result->max_total_time,
                result->stddev_total_time) < 0) {
        fclose(fp);
        return ATTN_FAILURE;
    }

    fclose(fp);
    return ATTN_SUCCESS;
}

int run_benchmark_suite(void) {
    attention_config_t cfg;
    attention_buffers_t buf;
    tensor_t *x = NULL;
    tensor_t *wq = NULL;
    tensor_t *wk = NULL;
    tensor_t *wv = NULL;
    tensor_t *out = NULL;
    timing_result_t result;
    int status = ATTN_FAILURE;

    buf.Q = NULL;
    buf.K = NULL;
    buf.V = NULL;
    buf.S = NULL;
    buf.P = NULL;

    cfg.N = 2U;
    cfg.D = 2U;
    cfg.DK = 2U;
    cfg.DV = 2U;
    cfg.tile_size = 32U;

    x = tensor_create(cfg.N, cfg.D);
    wq = tensor_create(cfg.D, cfg.DK);
    wk = tensor_create(cfg.D, cfg.DK);
    wv = tensor_create(cfg.D, cfg.DV);
    out = tensor_create(cfg.N, cfg.DV);
    if (x == NULL || wq == NULL || wk == NULL || wv == NULL || out == NULL) {
        goto cleanup;
    }

    x->data[0] = 1.0f; x->data[1] = 0.0f;
    x->data[2] = 0.0f; x->data[3] = 1.0f;

    wq->data[0] = 1.0f; wq->data[1] = 0.0f;
    wq->data[2] = 0.0f; wq->data[3] = 1.0f;

    wk->data[0] = 1.0f; wk->data[1] = 0.0f;
    wk->data[2] = 0.0f; wk->data[3] = 1.0f;

    wv->data[0] = 2.0f; wv->data[1] = 0.0f;
    wv->data[2] = 0.0f; wv->data[3] = 3.0f;

    if (attention_alloc_buffers(&cfg, &buf) != ATTN_SUCCESS) {
        goto cleanup;
    }

    if (benchmark_serial(&cfg, x, wq, wk, wv, &buf, out, 1, 3, &result) != ATTN_SUCCESS) {
        goto cleanup;
    }

    if (write_result_csv("results/serial_benchmark.csv", "serial", &cfg, 1, 3, 1, &result) != ATTN_SUCCESS) {
        goto cleanup;
    }

    printf("serial benchmark complete: total_time=%.9f seconds\n", result.total_time);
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
