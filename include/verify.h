#ifndef VERIFY_H
#define VERIFY_H

#include "tensor.h"

int verify_attention_outputs(
    const tensor_t *ref,
    const tensor_t *test,
    float abs_tol,
    float *max_abs_err
);

int verify_probability_row_sums(const tensor_t *probs, float abs_tol);
int verify_probability_nonnegative(const tensor_t *probs, float abs_tol);
int run_small_correctness_suite(void);

#endif /* VERIFY_H */
