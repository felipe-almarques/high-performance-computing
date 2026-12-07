/**
 * @file verify.c
 * @brief Verificação de corretude do produto distribuído.
 */
#include "verify.h"

#include "matrix.h"

#include <cblas.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* Reúne os blocos de C no processo 0. Retorna a matriz completa (N x N) no
 * processo 0 e NULL nos demais. */
static float *gather_c(const Grid *g, int n, const float *C_local)
{
    const int m_loc = part_size(n, g->pr, g->myrow);
    const int n_loc = part_size(n, g->pc, g->mycol);
    if (g->rank != 0) {
        MPI_Send(C_local, m_loc * n_loc, MPI_FLOAT, 0, 99, g->comm);
        return NULL;
    }
    float *C = xmalloc(sizeof(float) * (size_t)n * n);
    const int max_rows = part_size(n, g->pr, 0), max_cols = part_size(n, g->pc, 0);
    float *tmp = xmalloc(sizeof(float) * (size_t)max_rows * max_cols);
    for (int r = 0; r < g->size; r++) {
        int coords[2];
        MPI_Cart_coords(g->comm, r, 2, coords);
        const int rows = part_size(n, g->pr, coords[0]), cols = part_size(n, g->pc, coords[1]);
        const int row0 = part_start(n, g->pr, coords[0]), col0 = part_start(n, g->pc, coords[1]);
        const float *src = C_local;
        if (r != 0) {
            MPI_Recv(tmp, rows * cols, MPI_FLOAT, r, 99, g->comm, MPI_STATUS_IGNORE);
            src = tmp;
        }
        for (int i = 0; i < rows; i++)
            memcpy(C + (size_t)(row0 + i) * n + col0, src + (size_t)i * cols,
                   sizeof(float) * cols);
    }
    free(tmp);
    return C;
}

/* Referência em double: C_ref = A * B com cblas_dgemm. */
static void verify_full(int n, const float *C, double *err_rel, double *err_max)
{
    const size_t nn = (size_t)n * n;
    double *A = xmalloc(sizeof(double) * nn), *B = xmalloc(sizeof(double) * nn);
    double *R = xmalloc(sizeof(double) * nn);
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            A[(size_t)i * n + j] = matrix_value(SEED_A, i, j);
            B[(size_t)i * n + j] = matrix_value(SEED_B, i, j);
        }
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, n, n, 1.0, A, n, B, n, 0.0, R, n);

    double diff2 = 0.0, ref2 = 0.0, dmax = 0.0;
    for (size_t idx = 0; idx < nn; idx++) {
        const double d = (double)C[idx] - R[idx];
        diff2 += d * d;
        ref2 += R[idx] * R[idx];
        if (fabs(d) > dmax) dmax = fabs(d);
    }
    *err_rel = sqrt(diff2 / ref2);
    *err_max = dmax;
    free(A); free(B); free(R);
}

/* Teste de Freivalds: compara C x com A (B x) em double, custo O(N^2). */
static void verify_freivalds(int n, const float *C, double *err_rel)
{
    double *x = xmalloc(sizeof(double) * n), *bx = xmalloc(sizeof(double) * n);
    for (int j = 0; j < n; j++) x[j] = matrix_value(SEED_X, 0, j);

    for (int i = 0; i < n; i++) { /* bx = B x */
        double s = 0.0;
        for (int j = 0; j < n; j++) s += (double)matrix_value(SEED_B, i, j) * x[j];
        bx[i] = s;
    }
    double diff2 = 0.0, ref2 = 0.0;
    for (int i = 0; i < n; i++) { /* compara (C x)_i com (A bx)_i */
        double cx = 0.0, abx = 0.0;
        const float *c = C + (size_t)i * n;
        for (int j = 0; j < n; j++) {
            cx += (double)c[j] * x[j];
            abx += (double)matrix_value(SEED_A, i, j) * bx[j];
        }
        diff2 += (cx - abx) * (cx - abx);
        ref2 += abx * abx;
    }
    *err_rel = sqrt(diff2 / ref2);
    free(x); free(bx);
}

void verify_product(const Grid *g, const Options *opt, const float *C_local, VerifyResult *res)
{
    MPI_Barrier(g->comm);
    const double t0 = MPI_Wtime();
    double vals[4] = {0.0, 0.0, opt->tol > 0 ? opt->tol : opt->n * 0x1p-24, 0.0};

    float *C = gather_c(g, opt->n, C_local);
    if (g->rank == 0) {
        if (opt->verify == VERIFY_FULL) verify_full(opt->n, C, &vals[0], &vals[1]);
        else verify_freivalds(opt->n, C, &vals[0]);
        vals[3] = vals[0] <= vals[2]; /* NaN também reprova */
        free(C);
    }
    MPI_Bcast(vals, 4, MPI_DOUBLE, 0, g->comm);
    res->err_rel = vals[0];
    res->err_max = vals[1];
    res->tol = vals[2];
    res->pass = vals[3] != 0.0;
    res->seconds = MPI_Wtime() - t0;
}
