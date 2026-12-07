/**
 * @file kernels.c
 * @brief Kernels locais de multiplicação C += A * B (row-major).
 */
#include "kernels.h"

#include <cblas.h>
#include <stddef.h>

static inline int imin(int a, int b) { return a < b ? a : b; }

void gemm_blocked(int m, int n, int k, const float *restrict A, int lda,
                  const float *restrict B, int ldb, float *restrict C, int ldc, int tile)
{
    for (int ii = 0; ii < m; ii += tile) {
        const int ie = imin(ii + tile, m);
        for (int kk = 0; kk < k; kk += tile) {
            const int ke = imin(kk + tile, k);
            for (int jj = 0; jj < n; jj += tile) {
                const int je = imin(jj + tile, n);
                /* bloco C(ii:ie, jj:je) += A(ii:ie, kk:ke) * B(kk:ke, jj:je) */
                for (int i = ii; i < ie; i++) {
                    float *restrict c = C + (size_t)i * ldc;
                    const float *restrict a = A + (size_t)i * lda;
                    for (int p = kk; p < ke; p++) {
                        const float aip = a[p];
                        const float *restrict b = B + (size_t)p * ldb;
                        for (int j = jj; j < je; j++) c[j] += aip * b[j];
                    }
                }
            }
        }
    }
}

void gemm_blas(int m, int n, int k, const float *A, int lda, const float *B, int ldb,
               float *C, int ldc)
{
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m, n, k, 1.0f, A, lda, B, ldb,
                1.0f, C, ldc);
}
