/*
 * Gradiente Conjugado (pré-condicionado) distribuído.
 */
#ifndef SOLVER_H
#define SOLVER_H

#include "dist.h"

typedef struct {
    int iters;          /* iterações até ||r_k|| / ||b|| <= tol (ou maxit) */
    int converged;
    double res_rec;     /* ||r_k|| / ||b|| da recorrência do CG */
    double t_solve;     /* tempo da resolução neste processo */
    Timers tm;          /* tempos por fase neste processo */
    int nspmv, nred;    /* SpMVs e MPI_Allreduce executados */
    double *alpha, *beta; /* coeficientes do CG (para estimar o número de condição) */
} SolveResult;

/* Resolve A x = b com x0 = 0. bvec e x têm D->m entradas. Retorna != 0 se
 * p^T A p <= 0 (matriz não é definida positiva). */
int cg_solve(Dist *D, const double *bvec, double *x, SolveResult *R);

/* Estima lambda_min, lambda_max do operador (pré-condicionado) a partir da
 * matriz tridiagonal de Lanczos formada pelos coeficientes do CG. */
void cg_lanczos_extremes(const double *alpha, const double *beta, int k, double *lmin,
                         double *lmax);

#endif
