#include <math.h>
#include <stdio.h>

#include <cblas.h>

#include "matmul.h"
#include "tensor.h"

int main(void) {
    const float a[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    const float b[4] = {5.0f, 6.0f, 7.0f, 8.0f};
    const float expected[4] = {19.0f, 22.0f, 43.0f, 50.0f};
    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    tensor_t *ta = NULL;
    tensor_t *tb = NULL;
    tensor_t *tbt = NULL;
    tensor_t *out_nn = NULL;
    tensor_t *out_nt = NULL;
    int i;

    cblas_sgemm(CblasRowMajor,
                CblasNoTrans,
                CblasNoTrans,
                2,
                2,
                2,
                1.0f,
                a,
                2,
                b,
                2,
                0.0f,
                c,
                2);

    for (i = 0; i < 4; ++i) {
        if (fabsf(c[i] - expected[i]) > 1e-5f) {
            fprintf(stderr,
                    "CBLAS smoke test failed at index %d: got %.6f expected %.6f\n",
                    i,
                    c[i],
                    expected[i]);
            return 1;
        }
    }

    ta = tensor_create(2, 3);
    tb = tensor_create(3, 2);
    tbt = tensor_create(2, 3);
    out_nn = tensor_create(2, 2);
    out_nt = tensor_create(2, 2);
    if (ta == NULL || tb == NULL || tbt == NULL || out_nn == NULL || out_nt == NULL) {
        fprintf(stderr, "CBLAS wrapper smoke test allocation failed\n");
        tensor_free(ta);
        tensor_free(tb);
        tensor_free(tbt);
        tensor_free(out_nn);
        tensor_free(out_nt);
        return 1;
    }

    ta->data[0] = 1.0f; ta->data[1] = 2.0f; ta->data[2] = 3.0f;
    ta->data[3] = 4.0f; ta->data[4] = 5.0f; ta->data[5] = 6.0f;

    tb->data[0] = 7.0f; tb->data[1] = 8.0f;
    tb->data[2] = 9.0f; tb->data[3] = 10.0f;
    tb->data[4] = 11.0f; tb->data[5] = 12.0f;

    tbt->data[0] = 7.0f; tbt->data[1] = 9.0f; tbt->data[2] = 11.0f;
    tbt->data[3] = 8.0f; tbt->data[4] = 10.0f; tbt->data[5] = 12.0f;

    if (matmul_nn_blas(ta, tb, out_nn) != ATTN_SUCCESS ||
        matmul_nt_blas(ta, tbt, out_nt) != ATTN_SUCCESS) {
        fprintf(stderr, "CBLAS wrapper smoke test call failed\n");
        tensor_free(ta);
        tensor_free(tb);
        tensor_free(tbt);
        tensor_free(out_nn);
        tensor_free(out_nt);
        return 1;
    }

    if (fabsf(out_nn->data[0] - 58.0f) > 1e-5f ||
        fabsf(out_nn->data[1] - 64.0f) > 1e-5f ||
        fabsf(out_nn->data[2] - 139.0f) > 1e-5f ||
        fabsf(out_nn->data[3] - 154.0f) > 1e-5f ||
        fabsf(out_nt->data[0] - 58.0f) > 1e-5f ||
        fabsf(out_nt->data[1] - 64.0f) > 1e-5f ||
        fabsf(out_nt->data[2] - 139.0f) > 1e-5f ||
        fabsf(out_nt->data[3] - 154.0f) > 1e-5f) {
        fprintf(stderr, "CBLAS wrapper smoke test produced incorrect output\n");
        tensor_free(ta);
        tensor_free(tb);
        tensor_free(tbt);
        tensor_free(out_nn);
        tensor_free(out_nt);
        return 1;
    }

    tensor_free(ta);
    tensor_free(tb);
    tensor_free(tbt);
    tensor_free(out_nn);
    tensor_free(out_nt);

    puts("CBLAS smoke test passed");
    return 0;
}
