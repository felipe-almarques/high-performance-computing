#include "solver.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static void allreduce(Dist *D, double *v, int k, SolveResult *R)
{
    double t = MPI_Wtime();
    MPI_Allreduce(MPI_IN_PLACE, v, k, MPI_DOUBLE, MPI_SUM, D->comm);
    R->tm.red += MPI_Wtime() - t;
    R->nred++;
}

/* vetor local alocado e zerado pelas threads (first touch no nó NUMA certo) */
static double *vec_new(int64_t m)
{
    double *v = malloc((size_t)(m > 0 ? m : 1) * sizeof(double));
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < m; i++) v[i] = 0.0;
    return v;
}

/*
 * CG clássico (Hestenes-Stiefel), pré-condicionado por M = diag(A) se
 * --prec jacobi. Por iteração: 1 SpMV (com p.q fundido), 1 passada que
 * atualiza x, r e z e calcula r.z e r.r, e a atualização de p; 2 reduções.
 */
static int cg_classic(Dist *D, const double *bv, double *x, SolveResult *R, double *r,
                      double *p, double *q, double *z)
{
    const Options *o = D->o;
    const int64_t m = D->m;
    const int jac = o->prec == PREC_JACOBI;
    const double *dinv = D->dinv;
    double t = MPI_Wtime();
    double rz = 0.0, rr = 0.0, bb = 0.0;
#pragma omp parallel for schedule(static) reduction(+ : rz, rr, bb)
    for (int64_t i = 0; i < m; i++) {
        const double ri = bv[i], zi = jac ? dinv[i] * ri : ri;
        x[i] = 0.0;
        r[i] = ri;
        if (jac) z[i] = zi;
        p[i] = zi;
        rz += ri * zi;
        rr += ri * ri;
        bb += ri * ri;
    }
    R->tm.vec += MPI_Wtime() - t;
    double s0[3] = {rz, rr, bb};
    allreduce(D, s0, 3, R);
    rz = s0[0];
    rr = s0[1];
    bb = s0[2];
    R->iters = 0;
    R->res_rec = 0.0;
    R->converged = 1;
    if (bb == 0.0) return 0;
    const double bn = sqrt(bb);
    double res = sqrt(rr) / bn;
    int it = 0;
    while (res > o->tol && it < o->maxit) {
        double pq = dist_spmv(D, p, q, p, &R->tm); /* q = A p, pq = p.q local */
        R->nspmv++;
        allreduce(D, &pq, 1, R);
        if (!(pq > 0.0)) return 1;
        const double alpha = rz / pq;
        t = MPI_Wtime();
        double rzn = 0.0, rrn = 0.0;
#pragma omp parallel for schedule(static) reduction(+ : rzn, rrn)
        for (int64_t i = 0; i < m; i++) {
            x[i] += alpha * p[i];
            const double ri = r[i] - alpha * q[i];
            r[i] = ri;
            const double zi = jac ? dinv[i] * ri : ri;
            if (jac) z[i] = zi;
            rzn += ri * zi;
            rrn += ri * ri;
        }
        R->tm.vec += MPI_Wtime() - t;
        if (jac) {
            double s2[2] = {rzn, rrn};
            allreduce(D, s2, 2, R);
            rzn = s2[0];
            rrn = s2[1];
        } else {
            allreduce(D, &rrn, 1, R);
            rzn = rrn;
        }
        const double beta = rzn / rz;
        rz = rzn;
        R->alpha[it] = alpha;
        R->beta[it] = beta;
        t = MPI_Wtime();
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < m; i++) p[i] = z[i] + beta * p[i];
        R->tm.vec += MPI_Wtime() - t;
        it++;
        res = sqrt(rrn) / bn;
    }
    R->iters = it;
    R->res_rec = res;
    R->converged = res <= o->tol;
    return 0;
}

/*
 * CG de Chronopoulos e Gear (1989): reorganiza a recorrência para que os dois
 * produtos internos da iteração, gamma = r.u e delta = (A u).u, sejam
 * calculados juntos: 1 redução por iteração (com r.r para o critério de
 * parada), em vez de 2. Usa dois vetores a mais (s = A p e w = A u).
 */
static int cg_single(Dist *D, const double *bv, double *x, SolveResult *R, double *r,
                     double *u, double *w, double *p, double *s)
{
    const Options *o = D->o;
    const int64_t m = D->m;
    const int jac = o->prec == PREC_JACOBI;
    const double *dinv = D->dinv;
    double t = MPI_Wtime();
    double g = 0.0, rr = 0.0, bb = 0.0;
#pragma omp parallel for schedule(static) reduction(+ : g, rr, bb)
    for (int64_t i = 0; i < m; i++) {
        const double ri = bv[i], ui = jac ? dinv[i] * ri : ri;
        x[i] = 0.0;
        r[i] = ri;
        if (jac) u[i] = ui;
        p[i] = 0.0;
        s[i] = 0.0;
        g += ri * ui;
        rr += ri * ri;
        bb += ri * ri;
    }
    R->tm.vec += MPI_Wtime() - t;
    double delta = dist_spmv(D, u, w, u, &R->tm); /* w = A u, delta = u.w local */
    R->nspmv++;
    double s0[4] = {g, delta, rr, bb};
    allreduce(D, s0, 4, R);
    g = s0[0];
    delta = s0[1];
    rr = s0[2];
    bb = s0[3];
    R->iters = 0;
    R->res_rec = 0.0;
    R->converged = 1;
    if (bb == 0.0) return 0;
    if (!(delta > 0.0)) return 1;
    const double bn = sqrt(bb);
    double alpha = g / delta, beta = 0.0, res = sqrt(rr) / bn;
    int it = 0;
    while (res > o->tol && it < o->maxit) {
        t = MPI_Wtime();
        double gn = 0.0, rrn = 0.0;
#pragma omp parallel for schedule(static) reduction(+ : gn, rrn)
        for (int64_t i = 0; i < m; i++) {
            const double pi = u[i] + beta * p[i];
            const double si = w[i] + beta * s[i];
            p[i] = pi;
            s[i] = si;
            x[i] += alpha * pi;
            const double ri = r[i] - alpha * si;
            r[i] = ri; /* sem pré-condicionador, u e r são o mesmo vetor */
            const double ui = jac ? dinv[i] * ri : ri;
            if (jac) u[i] = ui;
            gn += ri * ui;
            rrn += ri * ri;
        }
        R->tm.vec += MPI_Wtime() - t;
        double dn = dist_spmv(D, u, w, u, &R->tm);
        R->nspmv++;
        if (jac) {
            double s3[3] = {gn, dn, rrn};
            allreduce(D, s3, 3, R);
            gn = s3[0];
            dn = s3[1];
            rrn = s3[2];
        } else {
            double s2[2] = {dn, rrn};
            allreduce(D, s2, 2, R);
            dn = s2[0];
            rrn = s2[1];
            gn = rrn;
        }
        const double betan = gn / g;
        const double den = dn - betan * gn / alpha;
        R->alpha[it] = alpha;
        R->beta[it] = betan;
        if (!(den > 0.0)) return 1;
        alpha = gn / den;
        beta = betan;
        g = gn;
        it++;
        res = sqrt(rrn) / bn;
    }
    R->iters = it;
    R->res_rec = res;
    R->converged = res <= o->tol;
    return 0;
}

int cg_solve(Dist *D, const double *bvec, double *x, SolveResult *R)
{
    const Options *o = D->o;
    const int64_t m = D->m;
    const int jac = o->prec == PREC_JACOBI;
    memset(&R->tm, 0, sizeof(R->tm));
    R->nspmv = R->nred = 0;
    if (!R->alpha) R->alpha = calloc((size_t)o->maxit + 1, sizeof(double));
    if (!R->beta) R->beta = calloc((size_t)o->maxit + 1, sizeof(double));
    double *r = vec_new(m), *p = vec_new(m), *q = vec_new(m);
    double *z = jac ? vec_new(m) : r;
    double *s = o->cg == CG_SINGLE ? vec_new(m) : NULL;
    MPI_Barrier(D->comm);
    double t0 = MPI_Wtime();
    int rc = o->cg == CG_CLASSIC ? cg_classic(D, bvec, x, R, r, p, q, z)
                                 : cg_single(D, bvec, x, R, r, z, q, p, s);
    R->t_solve = MPI_Wtime() - t0;
    free(r);
    free(p);
    free(q);
    if (jac) free(z);
    free(s);
    return rc;
}

/* número de autovalores menores que x da tridiagonal (d, e^2) */
static int sturm_count(const double *d, const double *e2, int k, double x)
{
    int cnt = 0;
    double q = 1.0;
    for (int i = 0; i < k; i++) {
        q = d[i] - x - (i > 0 ? e2[i - 1] / q : 0.0);
        if (fabs(q) < 1e-300) q = -1e-300;
        if (q < 0.0) cnt++;
    }
    return cnt;
}

void cg_lanczos_extremes(const double *alpha, const double *beta, int k, double *lmin,
                         double *lmax)
{
    *lmin = *lmax = 0.0;
    if (k <= 0) return;
    double *d = malloc((size_t)k * sizeof(double)), *e2 = malloc((size_t)k * sizeof(double));
    double lo = INFINITY, hi = -INFINITY;
    for (int j = 0; j < k; j++) {
        d[j] = 1.0 / alpha[j] + (j > 0 ? beta[j - 1] / alpha[j - 1] : 0.0);
        e2[j] = j < k - 1 ? beta[j] / (alpha[j] * alpha[j]) : 0.0;
    }
    for (int j = 0; j < k; j++) { /* Gershgorin */
        double rad = sqrt(e2[j]) + (j > 0 ? sqrt(e2[j - 1]) : 0.0);
        if (d[j] - rad < lo) lo = d[j] - rad;
        if (d[j] + rad > hi) hi = d[j] + rad;
    }
    hi += 1e-12 * fabs(hi) + 1e-300;
    double a = lo, b = hi;
    for (int it = 0; it < 300 && b - a > 1e-15 * fabs(b); it++) {
        double mid = 0.5 * (a + b);
        if (sturm_count(d, e2, k, mid) >= 1) b = mid; else a = mid;
    }
    *lmin = 0.5 * (a + b);
    a = lo;
    b = hi;
    for (int it = 0; it < 300 && b - a > 1e-15 * fabs(b); it++) {
        double mid = 0.5 * (a + b);
        if (sturm_count(d, e2, k, mid) >= k) b = mid; else a = mid;
    }
    *lmax = 0.5 * (a + b);
    free(d);
    free(e2);
}
