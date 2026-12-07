/**
 * @file jacobi_omp.c
 * @brief Variantes OpenMP do método de Jacobi 2D (ver jacobi_omp.h).
 */
#include "jacobi_omp.h"

#include <omp.h>
#include <string.h>

OmpVariant omp_variant_from_name(const char *name)
{
    if (!strcmp(name, "naive")) return OMP_NAIVE;
    if (!strcmp(name, "firsttouch")) return OMP_FIRSTTOUCH;
    if (!strcmp(name, "region")) return OMP_REGION;
    return OMP_INVALID;
}

/** Atualiza a linha interna i: v[i][1..n-2] a partir de u. */
static inline void row_update(const real *restrict u, real *restrict v, int n, int i)
{
    const real *restrict up = u + (size_t)(i - 1) * n;
    const real *restrict c = u + (size_t)i * n;
    const real *restrict dn = u + (size_t)(i + 1) * n;
    real *restrict out = v + (size_t)i * n;
#pragma omp simd
    for (int j = 1; j < n - 1; j++)
        out[j] = 0.25f * (((up[j] + dn[j]) + c[j - 1]) + c[j + 1]);
}

void omp_init(OmpVariant k, real *u, real *v, int n, unsigned long seed)
{
    if (k == OMP_NAIVE) {
        grid_init(u, n, seed);
        grid_init(v, n, seed);
        return;
    }
    /* Mesma distribuição estática de linhas usada no cálculo */
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) {
        grid_init_rows(u, n, seed, i, i + 1);
        grid_init_rows(v, n, seed, i, i + 1);
    }
}

real *jacobi_omp(OmpVariant k, real *u, real *v, int n, int iters)
{
    if (k == OMP_NAIVE || k == OMP_FIRSTTOUCH) {
        for (int it = 0; it < iters; it++) {
#pragma omp parallel for schedule(static)
            for (int i = 1; i < n - 1; i++) row_update(u, v, n, i);
            real *t = u;
            u = v;
            v = t;
        }
        return u;
    }
    /* region: uma região paralela; cada thread troca seus próprios ponteiros */
#pragma omp parallel firstprivate(u, v)
    {
        for (int it = 0; it < iters; it++) {
#pragma omp for schedule(static)
            for (int i = 1; i < n - 1; i++) row_update(u, v, n, i);
            /* barreira implícita do omp for: a iteração seguinte lê o que foi escrito */
            real *t = u;
            u = v;
            v = t;
        }
    }
    return (iters % 2) ? v : u;
}

double copy_bandwidth(real *a, real *b, size_t len, int iters)
{
#pragma omp parallel for schedule(static)
    for (size_t k = 0; k < len; k++) {
        a[k] = (real)k;
        b[k] = 0.0f;
    }
    const double t0 = omp_get_wtime();
#pragma omp parallel
    {
        for (int it = 0; it < iters; it++) {
            const real *restrict src = (it % 2) ? b : a;
            real *restrict dst = (it % 2) ? a : b;
#pragma omp for simd schedule(static)
            for (size_t k = 0; k < len; k++) dst[k] = src[k];
        }
    }
    return omp_get_wtime() - t0;
}
