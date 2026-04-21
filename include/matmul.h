#ifndef MATMUL_H
#define MATMUL_H

#include "tensor.h"

int matmul_nn_serial(const tensor_t *a, const tensor_t *b, tensor_t *out);
int matmul_nt_serial(const tensor_t *a, const tensor_t *b, tensor_t *out);
int matmul_nn_omp_naive(const tensor_t *a, const tensor_t *b, tensor_t *out);
int matmul_nt_omp_naive(const tensor_t *a, const tensor_t *b, tensor_t *out);
int matmul_nn_blas(const tensor_t *a, const tensor_t *b, tensor_t *out);
int matmul_nt_blas(const tensor_t *a, const tensor_t *b, tensor_t *out);
int matmul_reference(const tensor_t *a, const tensor_t *b, tensor_t *out);

#endif /* MATMUL_H */
