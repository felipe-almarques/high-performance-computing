#include "bell.h"

#include <stdlib.h>
#include <string.h>

#ifdef HAVE_CBLAS
#include <cblas.h>
#endif

void bell_free(Bell *A)
{
    free(A->len);
    free(A->col);
    free(A->val);
    memset(A, 0, sizeof(*A));
}

/* Acumula em acc[0..B) a contribuição dos blocos da linha de blocos i de A. */
#define BELL_ROW_PART(B, A, X)                                                   \
    if (A) {                                                                     \
        const int w_ = (A)->w;                                                   \
        const int len_ = full ? w_ : (A)->len[i];                                \
        const int *col_ = (A)->col + (size_t)i * w_;                             \
        const double *v_ = (A)->val + (size_t)i * w_ * (B) * (B);                \
        for (int k = 0; k < len_; k++) {                                         \
            const double *xb = (X) + (size_t)col_[k] * (B);                      \
            const double *a = v_ + (size_t)k * (B) * (B);                        \
            for (int r = 0; r < (B); r++) {                                      \
                double s = 0.0;                                                  \
                for (int c = 0; c < (B); c++) s += a[r * (B) + c] * xb[c];       \
                acc[r] += s;                                                     \
            }                                                                    \
        }                                                                        \
    }

/* Kernel com B fixo: o compilador desenrola os laços r e c. */
#define DEFINE_FIXED(B)                                                          \
    static double bell_kernel_##B(const Bell *A1, const double *x1, const Bell *A2, \
                                  const double *x2, double *y, int accumulate,   \
                                  int full, const double *dotv)                  \
    {                                                                            \
        double dot = 0.0;                                                        \
        const int nbr = A1->nbr;                                                 \
        _Pragma("omp parallel for schedule(static) reduction(+ : dot)")          \
        for (int i = 0; i < nbr; i++) {                                          \
            double acc[B];                                                       \
            for (int r = 0; r < (B); r++)                                        \
                acc[r] = accumulate ? y[(size_t)i * (B) + r] : 0.0;              \
            BELL_ROW_PART(B, A1, x1)                                             \
            BELL_ROW_PART(B, A2, x2)                                             \
            for (int r = 0; r < (B); r++) y[(size_t)i * (B) + r] = acc[r];       \
            if (dotv)                                                            \
                for (int r = 0; r < (B); r++) dot += dotv[(size_t)i * (B) + r] * acc[r]; \
        }                                                                        \
        return dot;                                                              \
    }

DEFINE_FIXED(1)
DEFINE_FIXED(2)
DEFINE_FIXED(3)
DEFINE_FIXED(4)
DEFINE_FIXED(5)
DEFINE_FIXED(6)
DEFINE_FIXED(7)
DEFINE_FIXED(8)
DEFINE_FIXED(10)
DEFINE_FIXED(12)
DEFINE_FIXED(16)

/* Kernel genérico: b lido em tempo de execução. */
static double bell_kernel_generic(const Bell *A1, const double *x1, const Bell *A2,
                                  const double *x2, double *y, int accumulate, int full,
                                  const double *dotv)
{
    double dot = 0.0;
    const int nbr = A1->nbr, b = A1->b;
#pragma omp parallel for schedule(static) reduction(+ : dot)
    for (int i = 0; i < nbr; i++) {
        double acc[BELL_BMAX];
        for (int r = 0; r < b; r++) acc[r] = accumulate ? y[(size_t)i * b + r] : 0.0;
        BELL_ROW_PART(b, A1, x1)
        BELL_ROW_PART(b, A2, x2)
        for (int r = 0; r < b; r++) y[(size_t)i * b + r] = acc[r];
        if (dotv)
            for (int r = 0; r < b; r++) dot += dotv[(size_t)i * b + r] * acc[r];
    }
    return dot;
}

#ifdef HAVE_CBLAS
/* Cada bloco denso é multiplicado por cblas_dgemv (OpenBLAS com 1 thread). */
#define BELL_ROW_PART_BLAS(A, X)                                                 \
    if (A) {                                                                     \
        const int w_ = (A)->w;                                                   \
        const int len_ = full ? w_ : (A)->len[i];                                \
        const int *col_ = (A)->col + (size_t)i * w_;                             \
        const double *v_ = (A)->val + (size_t)i * w_ * b * b;                    \
        for (int k = 0; k < len_; k++)                                           \
            cblas_dgemv(CblasRowMajor, CblasNoTrans, b, b, 1.0, v_ + (size_t)k * b * b, b, \
                        (X) + (size_t)col_[k] * b, 1, 1.0, acc, 1);              \
    }

static double bell_kernel_blas(const Bell *A1, const double *x1, const Bell *A2,
                               const double *x2, double *y, int accumulate, int full,
                               const double *dotv)
{
    double dot = 0.0;
    const int nbr = A1->nbr, b = A1->b;
#pragma omp parallel for schedule(static) reduction(+ : dot)
    for (int i = 0; i < nbr; i++) {
        double acc[BELL_BMAX];
        for (int r = 0; r < b; r++) acc[r] = accumulate ? y[(size_t)i * b + r] : 0.0;
        BELL_ROW_PART_BLAS(A1, x1)
        BELL_ROW_PART_BLAS(A2, x2)
        for (int r = 0; r < b; r++) y[(size_t)i * b + r] = acc[r];
        if (dotv)
            for (int r = 0; r < b; r++) dot += dotv[(size_t)i * b + r] * acc[r];
    }
    return dot;
}
#endif

BellKernel bell_kernel(int b, KernelMode mode)
{
#ifdef HAVE_CBLAS
    if (mode == KER_BLAS) return bell_kernel_blas;
#endif
    if (mode == KER_FIXED) {
        switch (b) {
        case 1: return bell_kernel_1;
        case 2: return bell_kernel_2;
        case 3: return bell_kernel_3;
        case 4: return bell_kernel_4;
        case 5: return bell_kernel_5;
        case 6: return bell_kernel_6;
        case 7: return bell_kernel_7;
        case 8: return bell_kernel_8;
        case 10: return bell_kernel_10;
        case 12: return bell_kernel_12;
        case 16: return bell_kernel_16;
        default: break;
        }
    }
    return bell_kernel_generic;
}
