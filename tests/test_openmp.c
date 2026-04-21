#include <omp.h>
#include <stdio.h>

int main(void) {
    int in_parallel = 0;
    int num_threads = 0;

#pragma omp parallel
    {
#pragma omp single
        {
            in_parallel = omp_in_parallel();
            num_threads = omp_get_num_threads();
        }
    }

    if (!in_parallel || num_threads < 1) {
        fprintf(stderr,
                "OpenMP smoke test failed: in_parallel=%d num_threads=%d\n",
                in_parallel,
                num_threads);
        return 1;
    }

    printf("OpenMP smoke test passed with %d thread(s)\n", num_threads);
    return 0;
}
