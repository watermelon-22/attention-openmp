UNAME_S := $(shell uname -s)
BREW := $(shell command -v brew 2>/dev/null)

COMMON_CFLAGS := -O2 -march=native -Wall -Wextra -std=c11
CC ?= gcc
MISSING_DEPS :=

ifeq ($(UNAME_S),Darwin)
CC := clang
LIBOMP_PREFIX := $(shell $(BREW) --prefix libomp 2>/dev/null)
OPENBLAS_PREFIX := $(shell $(BREW) --prefix openblas 2>/dev/null)
OPENMP_CFLAGS := -Xpreprocessor -fopenmp
OPENMP_CPPFLAGS :=
OPENMP_LDLIBS :=
CBLAS_LDLIBS :=
ifeq ($(wildcard $(LIBOMP_PREFIX)/include/omp.h),)
MISSING_DEPS += libomp
else
OPENMP_CPPFLAGS += -I$(LIBOMP_PREFIX)/include
OPENMP_LDLIBS += -L$(LIBOMP_PREFIX)/lib -lomp
endif
ifeq ($(wildcard $(OPENBLAS_PREFIX)/include/cblas.h),)
MISSING_DEPS += openblas
else
CBLAS_CPPFLAGS ?= -I$(OPENBLAS_PREFIX)/include
CBLAS_LDLIBS += -L$(OPENBLAS_PREFIX)/lib -lopenblas
endif
else
OPENMP_CFLAGS := -fopenmp
OPENMP_CPPFLAGS :=
CBLAS_CPPFLAGS ?= $(shell if [ -f /usr/include/cblas/cblas.h ]; then printf '%s' '-I/usr/include/cblas'; elif [ -f /usr/include/openblas/cblas.h ]; then printf '%s' '-I/usr/include/openblas'; elif [ -f /usr/local/include/cblas.h ]; then printf '%s' '-I/usr/local/include'; fi)
OPENMP_LDLIBS :=
CBLAS_LDLIBS := -lopenblas
endif

CFLAGS ?= $(COMMON_CFLAGS) $(OPENMP_CFLAGS)
CPPFLAGS ?= $(OPENMP_CPPFLAGS) $(CBLAS_CPPFLAGS) -Iinclude
LDLIBS ?= $(OPENMP_LDLIBS) $(CBLAS_LDLIBS) -lm
ATTENTION_MAIN_SRCS = src/main.c src/tensor.c src/matmul.c src/softmax.c src/attention_serial.c src/attention_omp_naive.c src/attention_omp_opt.c src/verify.c src/benchmark.c

.PHONY: all check-deps clean clean-results distclean

all: check-deps attention_main test_small test_openmp test_blas

check-deps:
ifeq ($(UNAME_S),Darwin)
ifneq ($(strip $(MISSING_DEPS)),)
	@printf '%s\n' 'Missing Homebrew dependencies: $(MISSING_DEPS)' 'Install with: brew install $(MISSING_DEPS)' >&2
	@exit 1
endif
endif

attention_main: $(ATTENTION_MAIN_SRCS)
	$(CC) $(CFLAGS) $(CPPFLAGS) -o $@ $(ATTENTION_MAIN_SRCS) $(LDLIBS)

test_small: tests/test_small.c src/tensor.c src/matmul.c src/softmax.c src/attention_serial.c src/attention_omp_naive.c src/attention_omp_opt.c
	$(CC) $(CFLAGS) $(CPPFLAGS) -o $@ tests/test_small.c src/tensor.c src/matmul.c src/softmax.c src/attention_serial.c src/attention_omp_naive.c src/attention_omp_opt.c $(LDLIBS)

test_openmp: tests/test_openmp.c
	$(CC) $(CFLAGS) $(CPPFLAGS) -o $@ $< $(OPENMP_LDLIBS) -lm

test_blas: tests/test_blas.c
	$(CC) $(COMMON_CFLAGS) $(CBLAS_CPPFLAGS) -Iinclude -o $@ tests/test_blas.c src/tensor.c src/matmul.c $(CBLAS_LDLIBS) -lm

clean:
	rm -f attention_main test_small test_openmp test_blas *.o

clean-results:
	rm -f results/raw-results/*.csv

distclean: clean clean-results
