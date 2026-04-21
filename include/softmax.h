#ifndef SOFTMAX_H
#define SOFTMAX_H

#include "tensor.h"

int scale_rows_serial(tensor_t *scores, float scale);
int softmax_rows_serial(tensor_t *scores);
int scale_rows_omp_naive(tensor_t *scores, float scale);
int softmax_rows_omp_naive(tensor_t *scores);
int softmax_rows_inplace(tensor_t *scores);

#endif /* SOFTMAX_H */
