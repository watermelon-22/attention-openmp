#include <math.h>
#include <stdio.h>

#include "attention.h"
#include "matmul.h"
#include "softmax.h"
#include "tensor.h"

static int check_close(float actual, float expected, float tol, const char *label) {
    if (fabsf(actual - expected) > tol) {
        fprintf(stderr, "test_small: FAIL (%s got %.8f expected %.8f)\n", label, actual, expected);
        return 0;
    }
    return 1;
}

static int check_row_sum(const tensor_t *tensor, size_t row, float expected, float tol) {
    size_t j;
    float sum = 0.0f;

    for (j = 0; j < tensor->cols; ++j) {
        sum += tensor->data[row * tensor->ld + j];
    }

    return check_close(sum, expected, tol, "softmax row sum");
}

int main(void) {
    tensor_t *a = tensor_create(2, 3);
    tensor_t *b = tensor_create(3, 2);
    tensor_t *bt = tensor_create(2, 3);
    tensor_t *out_nn = tensor_create(2, 2);
    tensor_t *out_nt = tensor_create(2, 2);
    tensor_t *scores = tensor_create(2, 3);
    tensor_t *diff_a = tensor_create(1, 4);
    tensor_t *diff_b = tensor_create(1, 4);
    tensor_t *x = tensor_create(2, 2);
    tensor_t *wq = tensor_create(2, 2);
    tensor_t *wk = tensor_create(2, 2);
    tensor_t *wv = tensor_create(2, 2);
    tensor_t *out_attn = tensor_create(2, 2);
    tensor_t *out_attn_omp = tensor_create(2, 2);
    tensor_t *out_attn_opt = tensor_create(2, 2);
    attention_config_t cfg;
    attention_buffers_t buf;
    attention_buffers_t buf_omp;
    attention_buffers_t buf_opt;
    float diff;
    int ok = 0;

    if (a == NULL || b == NULL || bt == NULL || out_nn == NULL || out_nt == NULL ||
        scores == NULL || diff_a == NULL || diff_b == NULL || x == NULL ||
        wq == NULL || wk == NULL || wv == NULL || out_attn == NULL ||
        out_attn_omp == NULL || out_attn_opt == NULL) {
        fprintf(stderr, "test_small: FAIL (allocation)\n");
        goto cleanup;
    }

    buf.Q = NULL;
    buf.K = NULL;
    buf.V = NULL;
    buf.S = NULL;
    buf.P = NULL;
    buf_omp.Q = NULL;
    buf_omp.K = NULL;
    buf_omp.V = NULL;
    buf_omp.S = NULL;
    buf_omp.P = NULL;
    buf_opt.Q = NULL;
    buf_opt.K = NULL;
    buf_opt.V = NULL;
    buf_opt.S = NULL;
    buf_opt.P = NULL;

    a->data[0] = 1.0f; a->data[1] = 2.0f; a->data[2] = 3.0f;
    a->data[3] = 4.0f; a->data[4] = 5.0f; a->data[5] = 6.0f;

    b->data[0] = 7.0f; b->data[1] = 8.0f;
    b->data[2] = 9.0f; b->data[3] = 10.0f;
    b->data[4] = 11.0f; b->data[5] = 12.0f;

    bt->data[0] = 7.0f; bt->data[1] = 9.0f; bt->data[2] = 11.0f;
    bt->data[3] = 8.0f; bt->data[4] = 10.0f; bt->data[5] = 12.0f;

    if (matmul_nn_serial(a, b, out_nn) != ATTN_SUCCESS ||
        matmul_nt_serial(a, bt, out_nt) != ATTN_SUCCESS) {
        fprintf(stderr, "test_small: FAIL (matmul call)\n");
        goto cleanup;
    }

    if (!check_close(out_nn->data[0], 58.0f, 1e-5f, "matmul_nn[0]") ||
        !check_close(out_nn->data[1], 64.0f, 1e-5f, "matmul_nn[1]") ||
        !check_close(out_nn->data[2], 139.0f, 1e-5f, "matmul_nn[2]") ||
        !check_close(out_nn->data[3], 154.0f, 1e-5f, "matmul_nn[3]") ||
        !check_close(out_nt->data[0], 58.0f, 1e-5f, "matmul_nt[0]") ||
        !check_close(out_nt->data[1], 64.0f, 1e-5f, "matmul_nt[1]") ||
        !check_close(out_nt->data[2], 139.0f, 1e-5f, "matmul_nt[2]") ||
        !check_close(out_nt->data[3], 154.0f, 1e-5f, "matmul_nt[3]")) {
        goto cleanup;
    }

    scores->data[0] = 1000.0f; scores->data[1] = 1001.0f; scores->data[2] = 1002.0f;
    scores->data[3] = 2.0f;    scores->data[4] = 2.0f;    scores->data[5] = 2.0f;
    if (softmax_rows_serial(scores) != ATTN_SUCCESS) {
        fprintf(stderr, "test_small: FAIL (softmax call)\n");
        goto cleanup;
    }

    if (!check_row_sum(scores, 0, 1.0f, 1e-5f) ||
        !check_row_sum(scores, 1, 1.0f, 1e-5f) ||
        !check_close(scores->data[3], 0.33333334f, 1e-5f, "softmax uniform[0]") ||
        !check_close(scores->data[4], 0.33333334f, 1e-5f, "softmax uniform[1]") ||
        !check_close(scores->data[5], 0.33333334f, 1e-5f, "softmax uniform[2]")) {
        goto cleanup;
    }

    diff_a->data[0] = 1.0f; diff_a->data[1] = -2.0f; diff_a->data[2] = 3.0f; diff_a->data[3] = -4.0f;
    diff_b->data[0] = 1.5f; diff_b->data[1] = -2.0f; diff_b->data[2] = 2.0f; diff_b->data[3] = -4.0f;
    diff = tensor_max_abs_diff(diff_a, diff_b);
    if (!check_close(diff, 1.0f, 1e-6f, "tensor_max_abs_diff")) {
        goto cleanup;
    }

    cfg.N = 2;
    cfg.D = 2;
    cfg.DK = 2;
    cfg.DV = 2;
    cfg.tile_size = 2;

    x->data[0] = 1.0f; x->data[1] = 0.0f;
    x->data[2] = 0.0f; x->data[3] = 1.0f;

    wq->data[0] = 1.0f; wq->data[1] = 0.0f;
    wq->data[2] = 0.0f; wq->data[3] = 1.0f;

    wk->data[0] = 1.0f; wk->data[1] = 0.0f;
    wk->data[2] = 0.0f; wk->data[3] = 1.0f;

    wv->data[0] = 2.0f; wv->data[1] = 0.0f;
    wv->data[2] = 0.0f; wv->data[3] = 3.0f;

    if (attention_alloc_buffers(&cfg, &buf) != ATTN_SUCCESS) {
        fprintf(stderr, "test_small: FAIL (attention_alloc_buffers)\n");
        goto cleanup;
    }

    if (attention_alloc_buffers(&cfg, &buf_omp) != ATTN_SUCCESS) {
        fprintf(stderr, "test_small: FAIL (attention_alloc_buffers omp)\n");
        attention_free_buffers(&buf);
        goto cleanup;
    }

    if (attention_alloc_buffers(&cfg, &buf_opt) != ATTN_SUCCESS) {
        fprintf(stderr, "test_small: FAIL (attention_alloc_buffers opt)\n");
        attention_free_buffers(&buf_omp);
        attention_free_buffers(&buf);
        goto cleanup;
    }

    if (attention_forward_serial(&cfg, x, wq, wk, wv, &buf, out_attn) != ATTN_SUCCESS) {
        fprintf(stderr, "test_small: FAIL (attention_forward_serial)\n");
        attention_free_buffers(&buf_omp);
        attention_free_buffers(&buf);
        goto cleanup;
    }

    if (attention_forward_omp_naive(&cfg, x, wq, wk, wv, &buf_omp, out_attn_omp) != ATTN_SUCCESS) {
        fprintf(stderr, "test_small: FAIL (attention_forward_omp_naive)\n");
        attention_free_buffers(&buf_opt);
        attention_free_buffers(&buf_omp);
        attention_free_buffers(&buf);
        goto cleanup;
    }

    if (attention_forward_omp_opt(&cfg, x, wq, wk, wv, &buf_opt, out_attn_opt) != ATTN_SUCCESS) {
        fprintf(stderr, "test_small: FAIL (attention_forward_omp_opt)\n");
        attention_free_buffers(&buf_opt);
        attention_free_buffers(&buf_omp);
        attention_free_buffers(&buf);
        goto cleanup;
    }

    if (!check_close(out_attn->data[0], 1.33952310f, 1e-5f, "attention[0]") ||
        !check_close(out_attn->data[1], 0.99071538f, 1e-5f, "attention[1]") ||
        !check_close(out_attn->data[2], 0.66047692f, 1e-5f, "attention[2]") ||
        !check_close(out_attn->data[3], 2.00928473f, 1e-5f, "attention[3]") ||
        !check_row_sum(buf.P, 0, 1.0f, 1e-5f) ||
        !check_row_sum(buf.P, 1, 1.0f, 1e-5f) ||
        !check_row_sum(buf_omp.P, 0, 1.0f, 1e-5f) ||
        !check_row_sum(buf_omp.P, 1, 1.0f, 1e-5f) ||
        !check_row_sum(buf_opt.P, 0, 1.0f, 1e-5f) ||
        !check_row_sum(buf_opt.P, 1, 1.0f, 1e-5f)) {
        attention_free_buffers(&buf_opt);
        attention_free_buffers(&buf);
        attention_free_buffers(&buf_omp);
        goto cleanup;
    }

    diff = tensor_max_abs_diff(out_attn, out_attn_omp);
    if (!check_close(diff, 0.0f, 1e-6f, "serial_vs_omp_output")) {
        attention_free_buffers(&buf_opt);
        attention_free_buffers(&buf_omp);
        attention_free_buffers(&buf);
        goto cleanup;
    }

    diff = tensor_max_abs_diff(buf.P, buf_omp.P);
    if (!check_close(diff, 0.0f, 1e-6f, "serial_vs_omp_probs")) {
        attention_free_buffers(&buf_opt);
        attention_free_buffers(&buf_omp);
        attention_free_buffers(&buf);
        goto cleanup;
    }

    diff = tensor_max_abs_diff(out_attn, out_attn_opt);
    if (!check_close(diff, 0.0f, 1e-6f, "serial_vs_opt_output")) {
        attention_free_buffers(&buf_opt);
        attention_free_buffers(&buf_omp);
        attention_free_buffers(&buf);
        goto cleanup;
    }

    diff = tensor_max_abs_diff(buf.P, buf_opt.P);
    if (!check_close(diff, 0.0f, 1e-6f, "serial_vs_opt_probs")) {
        attention_free_buffers(&buf_opt);
        attention_free_buffers(&buf_omp);
        attention_free_buffers(&buf);
        goto cleanup;
    }

    attention_free_buffers(&buf_opt);
    attention_free_buffers(&buf);
    attention_free_buffers(&buf_omp);
    puts("test_small: PASS");
    ok = 1;

cleanup:
    tensor_free(a);
    tensor_free(b);
    tensor_free(bt);
    tensor_free(out_nn);
    tensor_free(out_nt);
    tensor_free(scores);
    tensor_free(diff_a);
    tensor_free(diff_b);
    tensor_free(x);
    tensor_free(wq);
    tensor_free(wk);
    tensor_free(wv);
    tensor_free(out_attn);
    tensor_free(out_attn_omp);
    tensor_free(out_attn_opt);
    return ok ? 0 : 1;
}
