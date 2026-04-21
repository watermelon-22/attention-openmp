#ifndef ATTENTION_H
#define ATTENTION_H

#include <stddef.h>

#include "tensor.h"

typedef struct {
    size_t N;
    size_t D;
    size_t DK;
    size_t DV;
    size_t tile_size;
} attention_config_t;

typedef struct {
    tensor_t *Q;
    tensor_t *K;
    tensor_t *V;
    tensor_t *S;
    tensor_t *P;
} attention_buffers_t;

int attention_alloc_buffers(const attention_config_t *cfg, attention_buffers_t *buf);
void attention_free_buffers(attention_buffers_t *buf);
int attention_forward_serial(
    const attention_config_t *cfg,
    const tensor_t *x,
    const tensor_t *wq,
    const tensor_t *wk,
    const tensor_t *wv,
    attention_buffers_t *buf,
    tensor_t *out
);
int attention_forward_omp_naive(
    const attention_config_t *cfg,
    const tensor_t *x,
    const tensor_t *wq,
    const tensor_t *wk,
    const tensor_t *wv,
    attention_buffers_t *buf,
    tensor_t *out
);
int attention_forward_omp_opt(
    const attention_config_t *cfg,
    const tensor_t *x,
    const tensor_t *wq,
    const tensor_t *wk,
    const tensor_t *wv,
    attention_buffers_t *buf,
    tensor_t *out
);

/* Legacy compatibility wrappers. Prefer attention_forward_serial(). */
int attention_serial(const tensor_t *q, const tensor_t *k, const tensor_t *v, tensor_t *out);
int attention_omp_naive(const tensor_t *q, const tensor_t *k, const tensor_t *v, tensor_t *out);
int attention_omp_opt(const tensor_t *q, const tensor_t *k, const tensor_t *v, tensor_t *out);

#endif /* ATTENTION_H */
