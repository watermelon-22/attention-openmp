#ifndef TENSOR_H
#define TENSOR_H

#include <stddef.h>

enum {
    ATTN_SUCCESS = 0,
    ATTN_FAILURE = -1,
    ATTN_UNIMPLEMENTED = -2
};

typedef struct tensor_t {
    size_t rows;
    size_t cols;
    size_t ld;
    float *data;
} tensor_t;

typedef tensor_t Tensor;

tensor_t *tensor_create(size_t rows, size_t cols);
void tensor_free(tensor_t *tensor);
int tensor_fill_zero(tensor_t *tensor);
int tensor_fill_random(tensor_t *tensor, unsigned int seed);
int tensor_copy(tensor_t *dst, const tensor_t *src);
float tensor_max_abs_diff(const tensor_t *a, const tensor_t *b);
size_t tensor_numel(const tensor_t *tensor);
void tensor_print_shape(const tensor_t *tensor);
void tensor_print_partial(const tensor_t *tensor, size_t max_rows, size_t max_cols);

#endif /* TENSOR_H */
