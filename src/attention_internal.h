#ifndef ATTENTION_INTERNAL_H
#define ATTENTION_INTERNAL_H

#include "attention.h"

/*
 * Shared staged execution order for both forward implementations and benchmark
 * one-run paths:
 *   1. Q = X * WQ
 *   2. K = X * WK
 *   3. V = X * WV
 *   4. S = Q * K^T
 *   5. probability stage:
 *      - serial / omp_naive: scale S, copy S -> P, row-wise stable softmax on P
 *      - omp_opt (C2+): fuse scale and row-wise stable softmax into P
 *   8. O = P * V
 *
 * Keep benchmark timing wrappers in lockstep with these helpers so benchmark
 * paths and implementation paths exercise the same stage semantics.
 */

int attention_project_q_serial(const tensor_t *x, const tensor_t *wq, tensor_t *q);
int attention_project_k_serial(const tensor_t *x, const tensor_t *wk, tensor_t *k);
int attention_project_v_serial(const tensor_t *x, const tensor_t *wv, tensor_t *v);
int attention_scores_serial(const tensor_t *q, const tensor_t *k, tensor_t *scores);
int attention_probs_serial(tensor_t *scores, tensor_t *probs, float scale);
int attention_output_serial(const tensor_t *probs, const tensor_t *v, tensor_t *out);

int attention_project_q_omp_naive(const tensor_t *x, const tensor_t *wq, tensor_t *q);
int attention_project_k_omp_naive(const tensor_t *x, const tensor_t *wk, tensor_t *k);
int attention_project_v_omp_naive(const tensor_t *x, const tensor_t *wv, tensor_t *v);
int attention_scores_omp_naive(const tensor_t *q, const tensor_t *k, tensor_t *scores);
int attention_probs_omp_naive(tensor_t *scores, tensor_t *probs, float scale);
int attention_output_omp_naive(const tensor_t *probs, const tensor_t *v, tensor_t *out);

int attention_project_q_omp_opt(const attention_config_t *cfg, const tensor_t *x, const tensor_t *wq, tensor_t *q);
int attention_project_k_omp_opt(const attention_config_t *cfg, const tensor_t *x, const tensor_t *wk, tensor_t *k);
int attention_project_v_omp_opt(const attention_config_t *cfg, const tensor_t *x, const tensor_t *wv, tensor_t *v);
int attention_scores_omp_opt(const attention_config_t *cfg, const tensor_t *q, const tensor_t *k, tensor_t *scores);
int attention_probs_omp_opt(tensor_t *scores, tensor_t *probs, float scale);
int attention_output_omp_opt(const attention_config_t *cfg, const tensor_t *probs, const tensor_t *v, tensor_t *out);

#endif
