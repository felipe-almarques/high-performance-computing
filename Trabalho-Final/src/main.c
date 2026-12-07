/*
 * cg_bell: Gradiente Conjugado distribuído (MPI + OpenMP) com a matriz em
 * Block ELLPACK. Ver README.md para as opções e o formato da saída.
 *
 * Etapas (tempos medidos separadamente):
 *   1. processo 0 lê o .mtx (ou gera a matriz) e converte COO -> CSR;
 *   2. processo 0 calcula b = A x* (x* conhecida) em CSR e divide as linhas
 *      de blocos entre os processos;
 *   3. cada processo recebe suas linhas, monta o BELL local e o halo;
 *   4. resoluções medidas (-r) do CG a partir de x0 = 0;
 *   5. validação: resíduo verdadeiro ||b - A x|| / ||b|| e erro em relação a x*.
 */
#define _GNU_SOURCE
#include <math.h>
#include <mpi.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>

#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef HAVE_CBLAS
#include <cblas.h>
#endif

#include "dist.h"
#include "matrix.h"
#include "options.h"
#include "reorder.h"
#include "solver.h"

/* solução conhecida usada na validação */
static inline double xstar(int64_t i) { return 1.0 + 0.5 * sin(0.5 * (double)i); }

static const char *HDR_SETUP =
    "tag,matrix,n,nnz,b,np,nodes,ppn,threads,part,kernel,ell,t_read,t_csr,t_part,t_scatter,"
    "t_bell,t_halo,nblocks,slots,fill_block,fill_ell,bell_mb,csr_mb,wd_max,wo_max,ghost_sum,"
    "ghost_max,neigh_max,neigh_avg,halo_kb,work_imb,spmv_err,rss_mb,reorder,t_reorder,bw0,bw1";
static const char *HDR_RESULT =
    "tag,matrix,n,nnz,b,np,nodes,ppn,threads,part,comm,overlap,prec,cg,kernel,ell,rep,iters,"
    "converged,t_solve,t_iter,spmv_max,spmv_avg,halo_max,halo_avg,red_max,red_avg,vec_max,"
    "vec_avg,res_rec,nspmv,nred,reorder";
static const char *HDR_VERIFY =
    "tag,matrix,n,b,np,threads,prec,cg,iters,tol,res_rec,res_true,err_rel,err_inf,lmin,lmax,"
    "kappa,bound,within_bound,status,t_verify";

static double *vec_new(int64_t m)
{
    double *v = malloc((size_t)(m > 0 ? m : 1) * sizeof(double));
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < m; i++) v[i] = 0.0;
    return v;
}

static void matrix_label(const char *path, char *out, size_t len)
{
    if (strncmp(path, "gen:", 4) == 0) {
        snprintf(out, len, "%s", path + 4);
        for (char *c = out; *c; c++)
            if (*c == ':') *c = '-';
        return;
    }
    const char *s = strrchr(path, '/');
    snprintf(out, len, "%s", s ? s + 1 : path);
    char *dot = strstr(out, ".mtx");
    if (dot) *dot = '\0';
}

int main(int argc, char **argv)
{
    int provided, rank, P;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    MPI_Comm comm = MPI_COMM_WORLD;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &P);

    Options o;
    options_defaults(&o);
    if (options_parse(argc, argv, &o, rank)) {
        MPI_Finalize();
        return 1;
    }
    int nth = 1;
#ifdef _OPENMP
    if (o.threads > 0) omp_set_num_threads(o.threads);
    nth = omp_get_max_threads();
#endif
#ifdef HAVE_CBLAS
    openblas_set_num_threads(1); /* o paralelismo no nó é do OpenMP */
#endif

    /* nós e processos por nó (pelos nomes das máquinas) */
    char host[MPI_MAX_PROCESSOR_NAME] = {0};
    int hl, nodes = 1, ppn = P;
    MPI_Get_processor_name(host, &hl);
    char *hosts = rank == 0 ? malloc((size_t)P * MPI_MAX_PROCESSOR_NAME) : NULL;
    MPI_Gather(host, MPI_MAX_PROCESSOR_NAME, MPI_CHAR, hosts, MPI_MAX_PROCESSOR_NAME, MPI_CHAR, 0,
               comm);
    if (rank == 0) {
        nodes = 0;
        ppn = 0;
        for (int p = 0; p < P; p++) {
            int first = 1, cnt = 0;
            for (int q = 0; q < P; q++) {
                int same = strcmp(hosts + (size_t)p * MPI_MAX_PROCESSOR_NAME,
                                  hosts + (size_t)q * MPI_MAX_PROCESSOR_NAME) == 0;
                if (same && q < p) first = 0;
                cnt += same;
            }
            nodes += first;
            if (cnt > ppn) ppn = cnt;
        }
        free(hosts);
    }
    if (o.affinity) {
        char cpus[4096] = "";
#pragma omp parallel
        {
#pragma omp for ordered schedule(static, 1)
            for (int t = 0; t < nth; t++) {
#pragma omp ordered
                {
                    char tmp[16];
                    snprintf(tmp, sizeof(tmp), " %d", sched_getcpu());
                    strncat(cpus, tmp, sizeof(cpus) - strlen(cpus) - 1);
                }
            }
        }
        printf("AFF,%d,%s,threads=%d,cpus=%s\n", rank, host, nth, cpus);
        fflush(stdout);
    }

    char mname[256];
    matrix_label(o.matrix, mname, sizeof(mname));
    if (rank == 0) {
        printf("HSETUP,%s\nHRESULT,%s\nHVERIFY,%s\n", HDR_SETUP, HDR_RESULT, HDR_VERIFY);
        fflush(stdout);
    }

    /* ---- 1-2. leitura, CSR, b = A x*, partição (processo 0) ---- */
    Dist D;
    memset(&D, 0, sizeof(D));
    D.comm = comm;
    D.rank = rank;
    D.P = P;
    D.o = &o;
    D.b = o.b;
    D.starts = malloc(((size_t)P + 1) * sizeof(int));
    Csr A = {0};
    double *bglob = NULL;
    double t_read = 0, t_csr = 0, t_part = 0, t_reorder = 0;
    int64_t bw[2] = {0, 0};
    double *xs_glob = NULL;
    int ok = 1;
    char err[512] = "";
    if (rank == 0) {
        Coo C;
        MatInfo info;
        double t = MPI_Wtime();
        int rc = strncmp(o.matrix, "gen:", 4) == 0
                     ? gen_matrix(o.matrix, &C, &info, err, sizeof(err))
                     : mtx_read(o.matrix, &C, &info, err, sizeof(err));
        t_read = MPI_Wtime() - t;
        if (rc) {
            ok = 0;
        } else {
            t = MPI_Wtime();
            coo_to_csr(&C, &A);
            coo_free(&C);
            t_csr = MPI_Wtime() - t;
            printf("INFO,matrix=%s,field=%s,symmetry=%s,entries=%lld,lower=%lld,upper=%lld,"
                   "diag=%lld,n=%d,nnz=%lld\n",
                   mname, info.field, info.symmetry, (long long)info.entries,
                   (long long)info.lower, (long long)info.upper, (long long)info.diag, A.n,
                   (long long)A.nnz);
            if (o.check_sym) {
                double md;
                int64_t miss = csr_check_symmetry(&A, &md);
                printf("SYM,matrix=%s,missing=%lld,maxreldiff=%.3e,%s\n", mname, (long long)miss,
                       md, (miss == 0 && md <= 1e-14) ? "simetrica" : "NAO_SIMETRICA");
            }
            /* reordenação (opcional): resolve P A P^T y = P b com y* = P x* */
            xs_glob = malloc((size_t)A.n * sizeof(double));
            t = MPI_Wtime();
            bw[0] = csr_block_bandwidth(&A, o.b);
            if (o.reorder == REORDER_RCM) {
                int *perm = malloc((size_t)A.n * sizeof(int));
                rcm_block_perm(&A, o.b, perm);
                Csr B;
                csr_permute(&A, perm, &B);
                csr_free(&A);
                A = B;
                for (int i = 0; i < A.n; i++) xs_glob[i] = xstar(perm[i]);
                free(perm);
                bw[1] = csr_block_bandwidth(&A, o.b);
            } else {
                for (int i = 0; i < A.n; i++) xs_glob[i] = xstar(i);
                bw[1] = bw[0];
            }
            t_reorder = MPI_Wtime() - t;
            bglob = malloc((size_t)A.n * sizeof(double));
            csr_spmv(&A, xs_glob, bglob);
            t = MPI_Wtime();
            if (dist_partition(&A, o.b, P, o.part, D.starts)) {
                ok = 0;
                snprintf(err, sizeof(err), "%d linhas de blocos para %d processos",
                         (A.n + o.b - 1) / o.b, P);
            }
            t_part = MPI_Wtime() - t;
            D.n = A.n;
            D.nnz = A.nnz;
        }
        fflush(stdout);
    }
    MPI_Bcast(&ok, 1, MPI_INT, 0, comm);
    if (!ok) {
        if (rank == 0) fprintf(stderr, "erro: %s\n", err);
        MPI_Finalize();
        return 2;
    }
    int64_t hdr[2] = {D.n, D.nnz};
    MPI_Bcast(hdr, 2, MPI_INT64_T, 0, comm);
    D.n = (int)hdr[0];
    D.nnz = hdr[1];
    D.nb = (D.n + o.b - 1) / o.b;
    MPI_Bcast(D.starts, P + 1, MPI_INT, 0, comm);

    /* ---- 3. distribuição e montagem ---- */
    MPI_Barrier(comm);
    double t = MPI_Wtime();
    if (dist_scatter(&D, &A, bglob)) {
        if (rank == 0) fprintf(stderr, "erro: mais de 2^31 não nulos em um processo\n");
        MPI_Finalize();
        return 2;
    }
    double t_scatter = MPI_Wtime() - t;
    if (rank == 0) {
        csr_free(&A);
        free(bglob);
    }
    MPI_Barrier(comm);
    t = MPI_Wtime();
    int bad = dist_build(&D);
    double t_bell = MPI_Wtime() - t;
    MPI_Allreduce(MPI_IN_PLACE, &bad, 1, MPI_INT, MPI_MAX, comm);
    if (bad) {
        if (rank == 0) fprintf(stderr, "erro: diagonal nula ou negativa: a matriz não é SPD\n");
        MPI_Finalize();
        return 2;
    }
    t = MPI_Wtime();
    dist_halo_setup(&D);
    double t_halo = MPI_Wtime() - t;
    csr_free(&D.L);

    /* ---- estatísticas do formato e do halo ---- */
    const int bb = o.b * o.b;
    const int64_t nblk = D.Ad.nblocks + D.Ao.nblocks;
    const int64_t slots = (int64_t)D.nbl * (D.Ad.w + D.Ao.w);
    const int64_t work = o.ell_full ? slots : nblk;
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    int64_t isum[4] = {nblk, slots, D.nghost, D.nrecv};
    int64_t imax[6] = {D.Ad.w, D.Ao.w, D.nghost, D.nrecv, work, (int64_t)ru.ru_maxrss};
    MPI_Allreduce(MPI_IN_PLACE, isum, 4, MPI_INT64_T, MPI_SUM, comm);
    MPI_Allreduce(MPI_IN_PLACE, imax, 6, MPI_INT64_T, MPI_MAX, comm);
    double tmax[3] = {t_scatter, t_bell, t_halo};
    MPI_Allreduce(MPI_IN_PLACE, tmax, 3, MPI_DOUBLE, MPI_MAX, comm);

    /* SpMV distribuído (BELL) contra b = A x* calculado em CSR no processo 0 */
    double *xs = vec_new(D.m), *y = vec_new(D.m);
    {   /* x* (já na numeração reordenada) distribuída como b */
        int *cnt = malloc((size_t)P * sizeof(int)), *dsp = malloc((size_t)P * sizeof(int));
        for (int r = 0; r < P; r++) {
            const int64_t r0 = (int64_t)D.starts[r] * o.b, r1 = (int64_t)D.starts[r + 1] * o.b;
            dsp[r] = (int)r0;
            cnt[r] = (int)((r1 < D.n ? r1 : D.n) - r0);
        }
        MPI_Scatterv(xs_glob, cnt, dsp, MPI_DOUBLE, xs, D.nrows, MPI_DOUBLE, 0, comm);
        free(cnt);
        free(dsp);
        free(xs_glob);
    }
    Timers tdummy = {0};
    dist_spmv(&D, xs, y, NULL, &tdummy);
    double se[2] = {0, 0};
    for (int64_t i = 0; i < D.m; i++) {
        se[0] += (y[i] - D.bvec[i]) * (y[i] - D.bvec[i]);
        se[1] += D.bvec[i] * D.bvec[i];
    }
    MPI_Allreduce(MPI_IN_PLACE, se, 2, MPI_DOUBLE, MPI_SUM, comm);
    const double spmv_err = se[1] > 0 ? sqrt(se[0] / se[1]) : sqrt(se[0]);

    if (rank == 0) {
        const double bell_mb = ((double)isum[1] * (bb * 8.0 + 4.0) + 8.0 * D.nb) / 1e6;
        const double csr_mb = (12.0 * D.nnz + 8.0 * (D.n + 1)) / 1e6;
        printf("SETUP,%s,%s,%d,%lld,%d,%d,%d,%d,%d,%s,%s,%s,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,"
               "%lld,%lld,%.4f,%.4f,%.3f,%.3f,%lld,%lld,%lld,%lld,%lld,%.2f,%.3f,%.4f,%.3e,%.1f,"
               "%s,%.6f,%lld,%lld\n",
               o.tag, mname, D.n, (long long)D.nnz, o.b, P, nodes, ppn, nth, part_name(o.part),
               kernel_name(o.kernel), o.ell_full ? "full" : "trim", t_read, t_csr, t_part,
               tmax[0], tmax[1], tmax[2], (long long)isum[0], (long long)isum[1],
               (double)isum[0] * bb / D.nnz, (double)isum[1] * bb / D.nnz, bell_mb, csr_mb,
               (long long)imax[0], (long long)imax[1], (long long)isum[2], (long long)imax[2],
               (long long)imax[3], (double)isum[3] / P, isum[2] * o.b * 8.0 / 1e3,
               (double)imax[4] / ((o.ell_full ? (double)isum[1] : (double)isum[0]) / P),
               spmv_err, imax[5] / 1024.0, reorder_name(o.reorder), t_reorder,
               (long long)bw[0], (long long)bw[1]);
        fflush(stdout);
    }

    if (o.setup_only) {
        free(xs);
        free(y);
        dist_free(&D);
        MPI_Finalize();
        return 0;
    }

    /* ---- 4. resoluções ---- */
    double *x = vec_new(D.m);
    SolveResult R;
    memset(&R, 0, sizeof(R));
    int failed = 0;
    for (int rep = 0; rep < o.warmup + o.reps; rep++) {
        if (cg_solve(&D, D.bvec, x, &R)) {
            if (rank == 0) fprintf(stderr, "erro: p^T A p <= 0: a matriz não é SPD\n");
            failed = 1;
            break;
        }
        double tv[5] = {R.t_solve, R.tm.spmv, R.tm.halo, R.tm.red, R.tm.vec};
        double tm[5], ts[5];
        MPI_Reduce(tv, tm, 5, MPI_DOUBLE, MPI_MAX, 0, comm);
        MPI_Reduce(tv, ts, 5, MPI_DOUBLE, MPI_SUM, 0, comm);
        if (rank == 0 && rep >= o.warmup) {
            printf("RESULT,%s,%s,%d,%lld,%d,%d,%d,%d,%d,%s,%s,%d,%s,%s,%s,%s,%d,%d,%d,%.6f,%.6e,"
                   "%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.3e,%d,%d,%s\n",
                   o.tag, mname, D.n, (long long)D.nnz, o.b, P, nodes, ppn, nth,
                   part_name(o.part), comm_name(o.comm), o.overlap, prec_name(o.prec),
                   cg_name(o.cg), kernel_name(o.kernel), o.ell_full ? "full" : "trim",
                   rep - o.warmup, R.iters, R.converged, tm[0],
                   R.iters > 0 ? tm[0] / R.iters : 0.0, tm[1], ts[1] / P, tm[2], ts[2] / P, tm[3],
                   ts[3] / P, tm[4], ts[4] / P, R.res_rec, R.nspmv, R.nred,
                   reorder_name(o.reorder));
            fflush(stdout);
        }
    }

    /* ---- 5. validação (fora dos tempos medidos) ---- */
    int status_ok = 0;
    if (!failed) {
        MPI_Barrier(comm);
        t = MPI_Wtime();
        dist_spmv(&D, x, y, NULL, &tdummy);
        double s[4] = {0, 0, 0, 0}, mx[2] = {0, 0};
        for (int64_t i = 0; i < D.m; i++) {
            const double ri = D.bvec[i] - y[i], ei = x[i] - xs[i];
            s[0] += ri * ri;
            s[1] += D.bvec[i] * D.bvec[i];
            s[2] += ei * ei;
            s[3] += xs[i] * xs[i];
            if (fabs(ei) > mx[0]) mx[0] = fabs(ei);
            if (fabs(xs[i]) > mx[1]) mx[1] = fabs(xs[i]);
        }
        MPI_Allreduce(MPI_IN_PLACE, s, 4, MPI_DOUBLE, MPI_SUM, comm);
        MPI_Allreduce(MPI_IN_PLACE, mx, 2, MPI_DOUBLE, MPI_MAX, comm);
        const double res_true = sqrt(s[0] / s[1]), err_rel = sqrt(s[2] / s[3]);
        const double err_inf = mx[0] / mx[1];
        double lmin, lmax;
        cg_lanczos_extremes(R.alpha, R.beta, R.iters, &lmin, &lmax);
        const double kappa = lmin > 0 ? lmax / lmin : INFINITY;
        /* ||x - x*|| / ||x*|| <= kappa(A) ||b - A x|| / ||b|| (só vale para kappa(A),
         * isto é, sem pré-condicionador) */
        const double bound = o.prec == PREC_NONE ? kappa * res_true : NAN;
        const int within = o.prec == PREC_NONE ? err_rel <= 1.05 * bound + 1e-15 : -1;
        status_ok = R.converged && res_true <= 10.0 * o.tol && spmv_err <= 1e-12;
        const double t_verify = MPI_Wtime() - t;
        if (rank == 0) {
            printf("VERIFY,%s,%s,%d,%d,%d,%d,%s,%s,%d,%.1e,%.3e,%.3e,%.3e,%.3e,%.6e,%.6e,%.4e,"
                   "%.3e,%d,%s,%.4f\n",
                   o.tag, mname, D.n, o.b, P, nth, prec_name(o.prec), cg_name(o.cg), R.iters,
                   o.tol, R.res_rec, res_true, err_rel, err_inf, lmin, lmax, kappa, bound, within,
                   status_ok ? "OK" : "FALHOU", t_verify);
            fflush(stdout);
        }
    }

    free(R.alpha);
    free(R.beta);
    free(x);
    free(xs);
    free(y);
    dist_free(&D);
    MPI_Finalize();
    return failed ? 2 : (status_ok ? 0 : 3);
}
