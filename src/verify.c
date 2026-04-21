#include <math.h>

#include "attention.h"
#include "verify.h"

static int tensor_is_usable(const tensor_t *tensor) {
    return tensor != NULL && tensor->data != NULL && tensor->ld >= tensor->cols;
}

static int tensor_has_same_shape(const tensor_t *a, const tensor_t *b) {
    return tensor_is_usable(a) &&
           tensor_is_usable(b) &&
           a->rows == b->rows &&
           a->cols == b->cols;
}

static int tensor_all_finite(const tensor_t *tensor) {
    size_t i;
    size_t j;

    if (!tensor_is_usable(tensor)) {
        return 0;
    }

    for (i = 0; i < tensor->rows; ++i) {
        for (j = 0; j < tensor->cols; ++j) {
            if (!isfinite(tensor->data[i * tensor->ld + j])) {
                return 0;
            }
        }
    }

    return 1;
}

int verify_attention_outputs(
    const tensor_t *ref,
    const tensor_t *test,
    float abs_tol,
    float *max_abs_err
) {
    float diff;

    if (!tensor_has_same_shape(ref, test) || abs_tol < 0.0f) {
        if (max_abs_err != NULL) {
            *max_abs_err = INFINITY;
        }
        return ATTN_FAILURE;
    }

    diff = tensor_max_abs_diff(ref, test);
    if (max_abs_err != NULL) {
        *max_abs_err = diff;
    }

    if (!isfinite(diff) || diff > abs_tol) {
        return ATTN_FAILURE;
    }

    return ATTN_SUCCESS;
}

int verify_probability_row_sums(const tensor_t *probs, float abs_tol) {
    size_t i;
    size_t j;

    if (!tensor_is_usable(probs) || abs_tol < 0.0f) {
        return ATTN_FAILURE;
    }

    for (i = 0; i < probs->rows; ++i) {
        float sum = 0.0f;
        for (j = 0; j < probs->cols; ++j) {
            sum += probs->data[i * probs->ld + j];
        }

        if (!isfinite(sum) || fabsf(sum - 1.0f) > abs_tol) {
            return ATTN_FAILURE;
        }
    }

    return ATTN_SUCCESS;
}

int verify_probability_nonnegative(const tensor_t *probs, float abs_tol) {
    size_t i;
    size_t j;

    if (!tensor_is_usable(probs) || abs_tol < 0.0f) {
        return ATTN_FAILURE;
    }

    for (i = 0; i < probs->rows; ++i) {
        for (j = 0; j < probs->cols; ++j) {
            float value = probs->data[i * probs->ld + j];
            if (!isfinite(value) || value < -abs_tol) {
                return ATTN_FAILURE;
            }
        }
    }

    return ATTN_SUCCESS;
}

int run_small_correctness_suite(void) {
    attention_config_t cfg;
    attention_buffers_t buf;
    tensor_t *x = NULL;
    tensor_t *wq = NULL;
    tensor_t *wk = NULL;
    tensor_t *wv = NULL;
    tensor_t *out = NULL;
    tensor_t *expected = NULL;
    float max_abs_err = 0.0f;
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
    expected = tensor_create(cfg.N, cfg.DV);

    if (x == NULL || wq == NULL || wk == NULL || wv == NULL || out == NULL || expected == NULL) {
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

    expected->data[0] = 1.33952310f;
    expected->data[1] = 0.99071538f;
    expected->data[2] = 0.66047692f;
    expected->data[3] = 2.00928473f;

    if (attention_alloc_buffers(&cfg, &buf) != ATTN_SUCCESS) {
        goto cleanup;
    }

    if (attention_forward_serial(&cfg, x, wq, wk, wv, &buf, out) != ATTN_SUCCESS) {
        goto cleanup;
    }

    if (!tensor_all_finite(out)) {
        goto cleanup;
    }

    if (verify_attention_outputs(expected, out, 1e-5f, &max_abs_err) != ATTN_SUCCESS) {
        (void)max_abs_err;
        goto cleanup;
    }

    if (verify_probability_row_sums(buf.P, 1e-5f) != ATTN_SUCCESS) {
        goto cleanup;
    }

    if (verify_probability_nonnegative(buf.P, 1e-7f) != ATTN_SUCCESS) {
        goto cleanup;
    }

    status = ATTN_SUCCESS;

cleanup:
    attention_free_buffers(&buf);
    tensor_free(x);
    tensor_free(wq);
    tensor_free(wk);
    tensor_free(wv);
    tensor_free(out);
    tensor_free(expected);
    return status;
}
