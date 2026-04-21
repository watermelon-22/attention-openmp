#include <math.h>

#include "attention_internal.h"
#include "attention.h"
#include "matmul.h"
#include "softmax.h"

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

int attention_project_q_serial(const tensor_t *x, const tensor_t *wq, tensor_t *q) {
    return matmul_nn_serial(x, wq, q);
}

int attention_project_k_serial(const tensor_t *x, const tensor_t *wk, tensor_t *k) {
    return matmul_nn_serial(x, wk, k);
}

int attention_project_v_serial(const tensor_t *x, const tensor_t *wv, tensor_t *v) {
    return matmul_nn_serial(x, wv, v);
}

int attention_scores_serial(const tensor_t *q, const tensor_t *k, tensor_t *scores) {
    return matmul_nt_serial(q, k, scores);
}

int attention_probs_serial(tensor_t *scores, tensor_t *probs, float scale) {
    if (scale_rows_serial(scores, scale) != ATTN_SUCCESS ||
        tensor_copy(probs, scores) != ATTN_SUCCESS ||
        softmax_rows_serial(probs) != ATTN_SUCCESS) {
        return ATTN_FAILURE;
    }

    return ATTN_SUCCESS;
}

int attention_output_serial(const tensor_t *probs, const tensor_t *v, tensor_t *out) {
    return matmul_nn_serial(probs, v, out);
}

static int attention_qkv_to_output_serial(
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

    if (attention_scores_serial(q, k, scores) != ATTN_SUCCESS) {
        return ATTN_FAILURE;
    }

    if (attention_probs_serial(scores, probs, scale) != ATTN_SUCCESS) {
        return ATTN_FAILURE;
    }

    if (attention_output_serial(probs, v, out) != ATTN_SUCCESS) {
        return ATTN_FAILURE;
    }

    return ATTN_SUCCESS;
}

int attention_alloc_buffers(const attention_config_t *cfg, attention_buffers_t *buf) {
    if (!attention_config_is_valid(cfg) || buf == NULL) {
        return ATTN_FAILURE;
    }

    buf->Q = NULL;
    buf->K = NULL;
    buf->V = NULL;
    buf->S = NULL;
    buf->P = NULL;

    buf->Q = tensor_create(cfg->N, cfg->DK);
    buf->K = tensor_create(cfg->N, cfg->DK);
    buf->V = tensor_create(cfg->N, cfg->DV);
    buf->S = tensor_create(cfg->N, cfg->N);
    buf->P = tensor_create(cfg->N, cfg->N);

    if (buf->Q == NULL || buf->K == NULL || buf->V == NULL || buf->S == NULL || buf->P == NULL) {
        attention_free_buffers(buf);
        return ATTN_FAILURE;
    }

    return ATTN_SUCCESS;
}

void attention_free_buffers(attention_buffers_t *buf) {
    if (buf == NULL) {
        return;
    }

    tensor_free(buf->Q);
    tensor_free(buf->K);
    tensor_free(buf->V);
    tensor_free(buf->S);
    tensor_free(buf->P);

    buf->Q = NULL;
    buf->K = NULL;
    buf->V = NULL;
    buf->S = NULL;
    buf->P = NULL;
}

int attention_forward_serial(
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

    if (attention_project_q_serial(x, wq, buf->Q) != ATTN_SUCCESS ||
        attention_project_k_serial(x, wk, buf->K) != ATTN_SUCCESS ||
        attention_project_v_serial(x, wv, buf->V) != ATTN_SUCCESS) {
        return ATTN_FAILURE;
    }

    return attention_qkv_to_output_serial(buf->Q, buf->K, buf->V, buf->S, buf->P, out);
}

int attention_serial(const Tensor *q, const Tensor *k, const Tensor *v, Tensor *out) {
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

    status = attention_qkv_to_output_serial(q, k, v, scores, probs, out);
    tensor_free(scores);
    tensor_free(probs);
    return status;
}
