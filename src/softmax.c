#include <math.h>
#include <stddef.h>

#include "softmax.h"

static int tensor_is_usable(const tensor_t *tensor) {
    return tensor != NULL && tensor->data != NULL && tensor->ld >= tensor->cols;
}

int scale_rows_serial(tensor_t *scores, float scale) {
    size_t i;
    size_t j;

    if (!tensor_is_usable(scores)) {
        return ATTN_FAILURE;
    }

    for (i = 0; i < scores->rows; ++i) {
        for (j = 0; j < scores->cols; ++j) {
            scores->data[i * scores->ld + j] *= scale;
        }
    }

    return ATTN_SUCCESS;
}

int softmax_rows_serial(tensor_t *scores) {
    size_t i;
    size_t j;

    if (!tensor_is_usable(scores)) {
        return ATTN_FAILURE;
    }

    for (i = 0; i < scores->rows; ++i) {
        float row_max = scores->data[i * scores->ld];
        float row_sum = 0.0f;

        for (j = 1; j < scores->cols; ++j) {
            float value = scores->data[i * scores->ld + j];
            if (value > row_max) {
                row_max = value;
            }
        }

        for (j = 0; j < scores->cols; ++j) {
            float shifted = scores->data[i * scores->ld + j] - row_max;
            float exp_value = expf(shifted);
            scores->data[i * scores->ld + j] = exp_value;
            row_sum += exp_value;
        }

        if (row_sum == 0.0f) {
            return ATTN_FAILURE;
        }

        for (j = 0; j < scores->cols; ++j) {
            scores->data[i * scores->ld + j] /= row_sum;
        }
    }

    return ATTN_SUCCESS;
}

int scale_rows_omp_naive(tensor_t *scores, float scale) {
    size_t i;
    size_t j;

    if (!tensor_is_usable(scores)) {
        return ATTN_FAILURE;
    }

#pragma omp parallel for schedule(static)
    for (i = 0; i < scores->rows; ++i) {
        for (j = 0; j < scores->cols; ++j) {
            scores->data[i * scores->ld + j] *= scale;
        }
    }

    return ATTN_SUCCESS;
}

int softmax_rows_omp_naive(tensor_t *scores) {
    size_t i;
    int ok = 1;

    if (!tensor_is_usable(scores)) {
        return ATTN_FAILURE;
    }

#pragma omp parallel for schedule(static) reduction(&:ok)
    for (i = 0; i < scores->rows; ++i) {
        size_t j;
        float row_max = scores->data[i * scores->ld];
        float row_sum = 0.0f;

        for (j = 1; j < scores->cols; ++j) {
            float value = scores->data[i * scores->ld + j];
            if (value > row_max) {
                row_max = value;
            }
        }

        for (j = 0; j < scores->cols; ++j) {
            float shifted = scores->data[i * scores->ld + j] - row_max;
            float exp_value = expf(shifted);
            scores->data[i * scores->ld + j] = exp_value;
            row_sum += exp_value;
        }

        if (row_sum == 0.0f) {
            ok &= 0;
            continue;
        }

        for (j = 0; j < scores->cols; ++j) {
            scores->data[i * scores->ld + j] /= row_sum;
        }
    }

    return ok ? ATTN_SUCCESS : ATTN_FAILURE;
}

int softmax_rows_inplace(tensor_t *scores) {
    return softmax_rows_serial(scores);
}
