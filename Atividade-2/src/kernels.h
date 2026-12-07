/**
 * @file kernels.h
 * @brief Kernels locais de multiplicação C += A * B (row-major).
 */
#ifndef MATMUL_KERNELS_H
#define MATMUL_KERNELS_H

/**
 * C(m x n) += A(m x k) * B(k x n) em blocos (tiles) de tamanho @p tile, sem BLAS.
 * Laços em blocos ii-kk-jj e, dentro do bloco, ordem i-k-j: o laço interno em j
 * percorre linhas contíguas de B e C e é vetorizado pelo compilador.
 */
void gemm_blocked(int m, int n, int k, const float *A, int lda, const float *B, int ldb,
                  float *C, int ldc, int tile);

/** C(m x n) += A(m x k) * B(k x n) com cblas_sgemm (OpenBLAS). */
void gemm_blas(int m, int n, int k, const float *A, int lda, const float *B, int ldb,
               float *C, int ldc);

#endif
