#include <math.h>
#include <stddef.h>

#include "attention_internal.h"
#include "attention.h"
#include "matmul.h"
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

int attention_project_q_omp_naive(const tensor_t *x, const tensor_t *wq, tensor_t *q) {
    return matmul_nn_omp_naive(x, wq, q);
}

int attention_project_k_omp_naive(const tensor_t *x, const tensor_t *wk, tensor_t *k) {
    return matmul_nn_omp_naive(x, wk, k);
}

int attention_project_v_omp_naive(const tensor_t *x, const tensor_t *wv, tensor_t *v) {
    return matmul_nn_omp_naive(x, wv, v);
}

int attention_scores_omp_naive(const tensor_t *q, const tensor_t *k, tensor_t *scores) {
    return matmul_nt_omp_naive(q, k, scores);
}

int attention_probs_omp_naive(tensor_t *scores, tensor_t *probs, float scale) {
    if (scale_rows_omp_naive(scores, scale) != ATTN_SUCCESS ||
        tensor_copy(probs, scores) != ATTN_SUCCESS ||
        softmax_rows_omp_naive(probs) != ATTN_SUCCESS) {
        return ATTN_FAILURE;
    }

    return ATTN_SUCCESS;
}

int attention_output_omp_naive(const tensor_t *probs, const tensor_t *v, tensor_t *out) {
    return matmul_nn_omp_naive(probs, v, out);
}

static int attention_qkv_to_output_omp_naive(
    const tensor_t *q,
    const tensor_t *k,
    const tensor_t *v,
    tensor_t *scores,
    tensor_t *probs,
    tensor_t *out
) {
    float scale;

    if (!tensor_is_usable(q) || !tensor_is_usable(k) || !tensor_is_usable(v) ||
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

    if (attention_scores_omp_naive(q, k, scores) != ATTN_SUCCESS) {
        return ATTN_FAILURE;
    }

    if (attention_probs_omp_naive(scores, probs, scale) != ATTN_SUCCESS) {
        return ATTN_FAILURE;
    }

    if (attention_output_omp_naive(probs, v, out) != ATTN_SUCCESS) {
        return ATTN_FAILURE;
    }

    return ATTN_SUCCESS;
}

int attention_forward_omp_naive(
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

    if (attention_project_q_omp_naive(x, wq, buf->Q) != ATTN_SUCCESS ||
        attention_project_k_omp_naive(x, wk, buf->K) != ATTN_SUCCESS ||
        attention_project_v_omp_naive(x, wv, buf->V) != ATTN_SUCCESS) {
        return ATTN_FAILURE;
    }

    return attention_qkv_to_output_omp_naive(buf->Q, buf->K, buf->V, buf->S, buf->P, out);
}

int attention_omp_naive(const tensor_t *q, const tensor_t *k, const tensor_t *v, tensor_t *out) {
    tensor_t *scores;
    tensor_t *probs;
    int status;

    if (!tensor_is_usable(q) || !tensor_is_usable(k) || !tensor_is_usable(v) || !tensor_is_usable(out)) {
        return ATTN_FAILURE;
    }

    scores = tensor_create(q->rows, q->rows);
    probs = tensor_create(q->rows, q->rows);
    if (scores == NULL || probs == NULL) {
        tensor_free(scores);
        tensor_free(probs);
        return ATTN_FAILURE;
    }

    status = attention_qkv_to_output_omp_naive(q, k, v, scores, probs, out);
    tensor_free(scores);
    tensor_free(probs);
    return status;
}
