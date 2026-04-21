#include <limits.h>
#include <stddef.h>

#include <cblas.h>

#include "matmul.h"

static int tensor_is_usable(const tensor_t *tensor) {
    return tensor != NULL && tensor->data != NULL && tensor->ld >= tensor->cols;
}

static int tensor_dims_fit_blas_int(const tensor_t *tensor) {
    return tensor != NULL &&
           tensor->rows <= (size_t)INT_MAX &&
           tensor->cols <= (size_t)INT_MAX &&
           tensor->ld <= (size_t)INT_MAX;
}

int matmul_nn_serial(const tensor_t *a, const tensor_t *b, tensor_t *out) {
    size_t i;
    size_t j;
    size_t p;

    if (!tensor_is_usable(a) || !tensor_is_usable(b) || !tensor_is_usable(out)) {
        return ATTN_FAILURE;
    }

    if (a->cols != b->rows) {
        return ATTN_FAILURE;
    }

    if (out->rows != a->rows || out->cols != b->cols) {
        return ATTN_FAILURE;
    }

    for (i = 0; i < out->rows; ++i) {
        for (j = 0; j < out->cols; ++j) {
            float sum = 0.0f;
            for (p = 0; p < a->cols; ++p) {
                sum += a->data[i * a->ld + p] * b->data[p * b->ld + j];
            }
            out->data[i * out->ld + j] = sum;
        }
    }

    return ATTN_SUCCESS;
}

int matmul_nt_serial(const tensor_t *a, const tensor_t *b, tensor_t *out) {
    size_t i;
    size_t j;
    size_t p;

    if (!tensor_is_usable(a) || !tensor_is_usable(b) || !tensor_is_usable(out)) {
        return ATTN_FAILURE;
    }

    if (a->cols != b->cols) {
        return ATTN_FAILURE;
    }

    if (out->rows != a->rows || out->cols != b->rows) {
        return ATTN_FAILURE;
    }

    for (i = 0; i < out->rows; ++i) {
        for (j = 0; j < out->cols; ++j) {
            float sum = 0.0f;
            for (p = 0; p < a->cols; ++p) {
                sum += a->data[i * a->ld + p] * b->data[j * b->ld + p];
            }
            out->data[i * out->ld + j] = sum;
        }
    }

    return ATTN_SUCCESS;
}

int matmul_nn_omp_naive(const tensor_t *a, const tensor_t *b, tensor_t *out) {
    size_t i;
    size_t j;
    size_t p;

    if (!tensor_is_usable(a) || !tensor_is_usable(b) || !tensor_is_usable(out)) {
        return ATTN_FAILURE;
    }

    if (a->cols != b->rows) {
        return ATTN_FAILURE;
    }

    if (out->rows != a->rows || out->cols != b->cols) {
        return ATTN_FAILURE;
    }

#pragma omp parallel for schedule(static)
    for (i = 0; i < out->rows; ++i) {
        for (j = 0; j < out->cols; ++j) {
            float sum = 0.0f;
            for (p = 0; p < a->cols; ++p) {
                sum += a->data[i * a->ld + p] * b->data[p * b->ld + j];
            }
            out->data[i * out->ld + j] = sum;
        }
    }

    return ATTN_SUCCESS;
}

int matmul_nt_omp_naive(const tensor_t *a, const tensor_t *b, tensor_t *out) {
    size_t i;
    size_t j;
    size_t p;

    if (!tensor_is_usable(a) || !tensor_is_usable(b) || !tensor_is_usable(out)) {
        return ATTN_FAILURE;
    }

    if (a->cols != b->cols) {
        return ATTN_FAILURE;
    }

    if (out->rows != a->rows || out->cols != b->rows) {
        return ATTN_FAILURE;
    }

#pragma omp parallel for schedule(static)
    for (i = 0; i < out->rows; ++i) {
        for (j = 0; j < out->cols; ++j) {
            float sum = 0.0f;
            for (p = 0; p < a->cols; ++p) {
                sum += a->data[i * a->ld + p] * b->data[j * b->ld + p];
            }
            out->data[i * out->ld + j] = sum;
        }
    }

    return ATTN_SUCCESS;
}

int matmul_nn_blas(const tensor_t *a, const tensor_t *b, tensor_t *out) {
    if (!tensor_is_usable(a) || !tensor_is_usable(b) || !tensor_is_usable(out)) {
        return ATTN_FAILURE;
    }

    if (!tensor_dims_fit_blas_int(a) || !tensor_dims_fit_blas_int(b) || !tensor_dims_fit_blas_int(out)) {
        return ATTN_FAILURE;
    }

    if (a->cols != b->rows) {
        return ATTN_FAILURE;
    }

    if (out->rows != a->rows || out->cols != b->cols) {
        return ATTN_FAILURE;
    }

    cblas_sgemm(CblasRowMajor,
                CblasNoTrans,
                CblasNoTrans,
                (int)out->rows,
                (int)out->cols,
                (int)a->cols,
                1.0f,
                a->data,
                (int)a->ld,
                b->data,
                (int)b->ld,
                0.0f,
                out->data,
                (int)out->ld);

    return ATTN_SUCCESS;
}

int matmul_nt_blas(const tensor_t *a, const tensor_t *b, tensor_t *out) {
    if (!tensor_is_usable(a) || !tensor_is_usable(b) || !tensor_is_usable(out)) {
        return ATTN_FAILURE;
    }

    if (!tensor_dims_fit_blas_int(a) || !tensor_dims_fit_blas_int(b) || !tensor_dims_fit_blas_int(out)) {
        return ATTN_FAILURE;
    }

    if (a->cols != b->cols) {
        return ATTN_FAILURE;
    }

    if (out->rows != a->rows || out->cols != b->rows) {
        return ATTN_FAILURE;
    }

    cblas_sgemm(CblasRowMajor,
                CblasNoTrans,
                CblasTrans,
                (int)out->rows,
                (int)out->cols,
                (int)a->cols,
                1.0f,
                a->data,
                (int)a->ld,
                b->data,
                (int)b->ld,
                0.0f,
                out->data,
                (int)out->ld);

    return ATTN_SUCCESS;
}

int matmul_reference(const tensor_t *a, const tensor_t *b, tensor_t *out) {
    return matmul_nn_serial(a, b, out);
}
