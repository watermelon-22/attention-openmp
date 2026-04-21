#define _POSIX_C_SOURCE 200112L

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "tensor.h"

enum {
    TENSOR_ALIGNMENT = 64
};

static int tensor_is_valid(const tensor_t *tensor) {
    return tensor != NULL && tensor->data != NULL && tensor->ld >= tensor->cols;
}

static unsigned int tensor_lcg_next(unsigned int *state) {
    *state = (*state * 1664525U) + 1013904223U;
    return *state;
}

tensor_t *tensor_create(size_t rows, size_t cols) {
    tensor_t *tensor;
    size_t count;
    size_t bytes;

    if (rows == 0U || cols == 0U) {
        return NULL;
    }

    tensor = (tensor_t *)calloc(1, sizeof(*tensor));
    if (tensor == NULL) {
        return NULL;
    }

    tensor->rows = rows;
    tensor->cols = cols;
    tensor->ld = cols;

    count = rows * tensor->ld;
    bytes = count * sizeof(*tensor->data);
    if (posix_memalign((void **)&tensor->data, TENSOR_ALIGNMENT, bytes) != 0) {
        free(tensor);
        return NULL;
    }

    memset(tensor->data, 0, bytes);
    return tensor;
}

void tensor_free(tensor_t *tensor) {
    if (tensor == NULL) {
        return;
    }

    free(tensor->data);
    free(tensor);
}

int tensor_fill_zero(tensor_t *tensor) {
    if (!tensor_is_valid(tensor)) {
        return ATTN_FAILURE;
    }

    memset(tensor->data, 0, tensor_numel(tensor) * sizeof(*tensor->data));
    return ATTN_SUCCESS;
}

int tensor_fill_random(tensor_t *tensor, unsigned int seed) {
    size_t i;
    size_t count;
    unsigned int state;

    if (!tensor_is_valid(tensor)) {
        return ATTN_FAILURE;
    }

    count = tensor_numel(tensor);
    state = seed;
    for (i = 0; i < count; ++i) {
        unsigned int value = tensor_lcg_next(&state);
        tensor->data[i] = ((float)(value & 0xFFFFU) / 65535.0f) - 0.5f;
    }

    return ATTN_SUCCESS;
}

int tensor_copy(tensor_t *dst, const tensor_t *src) {
    if (!tensor_is_valid(dst) || !tensor_is_valid(src)) {
        return ATTN_FAILURE;
    }

    if (dst->rows != src->rows || dst->cols != src->cols || dst->ld != src->ld) {
        return ATTN_FAILURE;
    }

    memcpy(dst->data, src->data, tensor_numel(src) * sizeof(*src->data));
    return ATTN_SUCCESS;
}

float tensor_max_abs_diff(const tensor_t *a, const tensor_t *b) {
    size_t i;
    size_t count;
    float max_diff = 0.0f;

    if (!tensor_is_valid(a) || !tensor_is_valid(b)) {
        return INFINITY;
    }

    if (a->rows != b->rows || a->cols != b->cols || a->ld != b->ld) {
        return INFINITY;
    }

    count = tensor_numel(a);
    for (i = 0; i < count; ++i) {
        float diff = fabsf(a->data[i] - b->data[i]);
        if (diff > max_diff) {
            max_diff = diff;
        }
    }

    return max_diff;
}

size_t tensor_numel(const tensor_t *tensor) {
    if (tensor == NULL) {
        return 0U;
    }

    return tensor->rows * tensor->ld;
}

void tensor_print_shape(const tensor_t *tensor) {
    if (tensor == NULL) {
        puts("tensor(NULL)");
        return;
    }

    printf("tensor(rows=%zu, cols=%zu, ld=%zu)\n", tensor->rows, tensor->cols, tensor->ld);
}

void tensor_print_partial(const tensor_t *tensor, size_t max_rows, size_t max_cols) {
    size_t i;
    size_t j;
    size_t rows_to_print;
    size_t cols_to_print;

    if (!tensor_is_valid(tensor)) {
        puts("tensor(NULL)");
        return;
    }

    rows_to_print = tensor->rows < max_rows ? tensor->rows : max_rows;
    cols_to_print = tensor->cols < max_cols ? tensor->cols : max_cols;

    printf("tensor(rows=%zu, cols=%zu, ld=%zu)\n", tensor->rows, tensor->cols, tensor->ld);
    for (i = 0; i < rows_to_print; ++i) {
        printf("[");
        for (j = 0; j < cols_to_print; ++j) {
            if (j > 0U) {
                printf(", ");
            }
            printf("% .4f", tensor->data[i * tensor->ld + j]);
        }
        if (cols_to_print < tensor->cols) {
            printf(", ...");
        }
        printf("]\n");
    }

    if (rows_to_print < tensor->rows) {
        puts("...");
    }
}
