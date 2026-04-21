#ifndef BENCHMARK_H
#define BENCHMARK_H

#include "attention.h"

typedef struct {
    double q_time;
    double k_time;
    double v_time;
    double score_time;
    double softmax_time;
    double output_time;
    double total_time;
    double median_total_time;
    double min_total_time;
    double max_total_time;
    double stddev_total_time;
} timing_result_t;

double wall_time_seconds(void);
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
);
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
);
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
);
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
);
int write_result_csv(
    const char *filename,
    const char *version_name,
    const attention_config_t *cfg,
    int threads,
    int runs,
    int warmup_runs,
    const timing_result_t *result
);
int run_benchmark_suite(void);

#endif /* BENCHMARK_H */
