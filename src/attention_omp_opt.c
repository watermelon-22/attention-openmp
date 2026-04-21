#include <math.h>
#include <stddef.h>

#include "attention_internal.h"
#include "attention.h"
#include "softmax.h"
#include "tensor.h"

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

static size_t min_size(size_t a, size_t b) {
    return a < b ? a : b;
}

static int blocked_matmul_nn_omp_opt(
    const tensor_t *a,
    const tensor_t *b,
    tensor_t *out,
    size_t tile_size
) {
    size_t ii;
    size_t jj;
    size_t kk;

    if (!tensor_is_usable(a) || !tensor_is_usable(b) || !tensor_is_usable(out) || tile_size == 0U) {
        return ATTN_FAILURE;
    }

    if (a->cols != b->rows) {
        return ATTN_FAILURE;
    }

    if (out->rows != a->rows || out->cols != b->cols) {
        return ATTN_FAILURE;
    }

#pragma omp parallel for schedule(static)
    for (ii = 0; ii < out->rows; ii += tile_size) {
        for (jj = 0; jj < out->cols; jj += tile_size) {
            size_t i_end = min_size(ii + tile_size, out->rows);
            size_t j_end = min_size(jj + tile_size, out->cols);
            size_t i;
            size_t j;

            for (i = ii; i < i_end; ++i) {
                for (j = jj; j < j_end; ++j) {
                    out->data[i * out->ld + j] = 0.0f;
                }
            }

            for (kk = 0; kk < a->cols; kk += tile_size) {
                size_t k_end = min_size(kk + tile_size, a->cols);
                size_t i;
                size_t k;

                for (i = ii; i < i_end; ++i) {
                    const float *a_row = &a->data[i * a->ld];
                    float *out_row = &out->data[i * out->ld];

                    for (k = kk; k < k_end; ++k) {
                        const float a_value = a_row[k];
                        const float *b_row = &b->data[k * b->ld];
                        size_t j;

#pragma omp simd
                        for (j = jj; j < j_end; ++j) {
                            out_row[j] += a_value * b_row[j];
                        }
                    }
                }
            }
        }
    }

    return ATTN_SUCCESS;
}

static int blocked_matmul_nt_omp_opt(
    const tensor_t *a,
    const tensor_t *b,
    tensor_t *out,
    size_t tile_size
) {
    size_t ii;
    size_t jj;
    size_t kk;

    if (!tensor_is_usable(a) || !tensor_is_usable(b) || !tensor_is_usable(out) || tile_size == 0U) {
        return ATTN_FAILURE;
    }

    if (a->cols != b->cols) {
        return ATTN_FAILURE;
    }

    if (out->rows != a->rows || out->cols != b->rows) {
        return ATTN_FAILURE;
    }

#pragma omp parallel for schedule(static)
    for (ii = 0; ii < out->rows; ii += tile_size) {
        for (jj = 0; jj < out->cols; jj += tile_size) {
            size_t i_end = min_size(ii + tile_size, out->rows);
            size_t j_end = min_size(jj + tile_size, out->cols);
            size_t i;
            size_t j;

            for (i = ii; i < i_end; ++i) {
                for (j = jj; j < j_end; ++j) {
                    out->data[i * out->ld + j] = 0.0f;
                }
            }

            for (kk = 0; kk < a->cols; kk += tile_size) {
                size_t k_end = min_size(kk + tile_size, a->cols);
                size_t i;
                size_t j;
                size_t k;

                for (i = ii; i < i_end; ++i) {
                    const float *a_row = &a->data[i * a->ld];
                    float *out_row = &out->data[i * out->ld];

                    for (j = jj; j < j_end; ++j) {
                        const float *b_row = &b->data[j * b->ld];
                        float sum = out_row[j];

#pragma omp simd reduction(+:sum)
                        for (k = kk; k < k_end; ++k) {
                            sum += a_row[k] * b_row[k];
                        }
                        out_row[j] = sum;
                    }
                }
            }
        }
    }

    return ATTN_SUCCESS;
}

int attention_project_q_omp_opt(const attention_config_t *cfg, const tensor_t *x, const tensor_t *wq, tensor_t *q) {
    if (!attention_config_is_valid(cfg)) {
        return ATTN_FAILURE;
    }
    return blocked_matmul_nn_omp_opt(x, wq, q, cfg->tile_size);
}

int attention_project_k_omp_opt(const attention_config_t *cfg, const tensor_t *x, const tensor_t *wk, tensor_t *k) {
    if (!attention_config_is_valid(cfg)) {
        return ATTN_FAILURE;
    }
    return blocked_matmul_nn_omp_opt(x, wk, k, cfg->tile_size);
}

int attention_project_v_omp_opt(const attention_config_t *cfg, const tensor_t *x, const tensor_t *wv, tensor_t *v) {
    if (!attention_config_is_valid(cfg)) {
        return ATTN_FAILURE;
    }
    return blocked_matmul_nn_omp_opt(x, wv, v, cfg->tile_size);
}

int attention_scores_omp_opt(const attention_config_t *cfg, const tensor_t *q, const tensor_t *k, tensor_t *scores) {
    if (!attention_config_is_valid(cfg)) {
        return ATTN_FAILURE;
    }
    return blocked_matmul_nt_omp_opt(q, k, scores, cfg->tile_size);
}

int attention_probs_omp_opt(tensor_t *scores, tensor_t *probs, float scale) {
    size_t i;
    int ok = 1;

    if (!tensor_is_usable(scores) || !tensor_is_usable(probs)) {
        return ATTN_FAILURE;
    }

    if (scores->rows != probs->rows || scores->cols != probs->cols) {
        return ATTN_FAILURE;
    }

#pragma omp parallel for schedule(static) reduction(&:ok)
    for (i = 0; i < scores->rows; ++i) {
        size_t j;
        float row_max = scores->data[i * scores->ld] * scale;
        float row_sum = 0.0f;

        for (j = 1; j < scores->cols; ++j) {
            float scaled_value = scores->data[i * scores->ld + j] * scale;
            if (scaled_value > row_max) {
                row_max = scaled_value;
            }
        }

        for (j = 0; j < scores->cols; ++j) {
            float scaled_value = scores->data[i * scores->ld + j] * scale;
            float exp_value = expf(scaled_value - row_max);
            probs->data[i * probs->ld + j] = exp_value;
            row_sum += exp_value;
        }

        if (row_sum == 0.0f) {
            ok &= 0;
            continue;
        }

        for (j = 0; j < probs->cols; ++j) {
            probs->data[i * probs->ld + j] /= row_sum;
        }
    }

    return ok ? ATTN_SUCCESS : ATTN_FAILURE;
}

int attention_output_omp_opt(const attention_config_t *cfg, const tensor_t *probs, const tensor_t *v, tensor_t *out) {
    if (!attention_config_is_valid(cfg)) {
        return ATTN_FAILURE;
    }
    return blocked_matmul_nn_omp_opt(probs, v, out, cfg->tile_size);
}

static int attention_qkv_to_output_omp_opt(
    const attention_config_t *cfg,
    const tensor_t *q,
    const tensor_t *k,
    const tensor_t *v,
    tensor_t *scores,
    tensor_t *probs,
    tensor_t *out
) {
    float scale;

    if (!attention_config_is_valid(cfg) ||
        !tensor_is_usable(q) || !tensor_is_usable(k) || !tensor_is_usable(v) ||
        !tensor_is_usable(scores) || !tensor_is_usable(probs) || !tensor_is_usable(out)) {
        return ATTN_FAILURE;
    }

    if (q->rows != k->rows || q->cols != k->cols || v->rows != q->rows) {
        return ATTN_FAILURE;
    }

    if (scores->rows != q->rows || scores->cols != q->rows ||
        probs->rows != q->rows || probs->cols != q->rows ||
        out->rows != q->rows || out->cols != v->cols) {
        return ATTN_FAILURE;
    }

    scale = 1.0f / sqrtf((float)q->cols);

    if (attention_scores_omp_opt(cfg, q, k, scores) != ATTN_SUCCESS) {
        return ATTN_FAILURE;
    }

    if (attention_probs_omp_opt(scores, probs, scale) != ATTN_SUCCESS) {
        return ATTN_FAILURE;
    }

    if (attention_output_omp_opt(cfg, probs, v, out) != ATTN_SUCCESS) {
        return ATTN_FAILURE;
    }

    return ATTN_SUCCESS;
}

int attention_forward_omp_opt(
    const attention_config_t *cfg,
    const tensor_t *x,
    const tensor_t *wq,
    const tensor_t *wk,
    const tensor_t *wv,
    attention_buffers_t *buf,
    tensor_t *out
) {
    if (!attention_config_is_valid(cfg) || !attention_buffers_match_config(cfg, buf)) {
        return ATTN_FAILURE;
    }

    if (!tensor_has_shape(x, cfg->N, cfg->D) ||
        !tensor_has_shape(wq, cfg->D, cfg->DK) ||
        !tensor_has_shape(wk, cfg->D, cfg->DK) ||
        !tensor_has_shape(wv, cfg->D, cfg->DV) ||
        !tensor_has_shape(out, cfg->N, cfg->DV)) {
        return ATTN_FAILURE;
    }

    if (attention_project_q_omp_opt(cfg, x, wq, buf->Q) != ATTN_SUCCESS ||
        attention_project_k_omp_opt(cfg, x, wk, buf->K) != ATTN_SUCCESS ||
        attention_project_v_omp_opt(cfg, x, wv, buf->V) != ATTN_SUCCESS) {
        return ATTN_FAILURE;
    }

    return attention_qkv_to_output_omp_opt(cfg, buf->Q, buf->K, buf->V, buf->S, buf->P, out);
}

int attention_omp_opt(const tensor_t *q, const tensor_t *k, const tensor_t *v, tensor_t *out) {
    attention_config_t cfg;
    tensor_t *scores;
    tensor_t *probs;
    int status;

    if (!tensor_is_usable(q) || !tensor_is_usable(k) || !tensor_is_usable(v) || !tensor_is_usable(out)) {
        return ATTN_FAILURE;
    }

    cfg.N = q->rows;
    cfg.D = q->cols;
    cfg.DK = q->cols;
    cfg.DV = v->cols;
    cfg.tile_size = 32U;

    scores = tensor_create(q->rows, q->rows);
    probs = tensor_create(q->rows, q->rows);
    if (scores == NULL || probs == NULL) {
        tensor_free(scores);
        tensor_free(probs);
        return ATTN_FAILURE;
    }

    status = attention_qkv_to_output_omp_opt(&cfg, q, k, v, scores, probs, out);
    tensor_free(scores);
    tensor_free(probs);
    return status;
}
