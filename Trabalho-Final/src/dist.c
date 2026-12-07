#include "dist.h"

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TAG_HALO 77

static inline int imin(int a, int b) { return a < b ? a : b; }

static int int_cmp(const void *a, const void *b)
{
    int x = *(const int *)a, y = *(const int *)b;
    return (x > y) - (x < y);
}

/* posição de key em v[0..n) (ordenado), ou -1 */
static inline int bsearch_int(const int *v, int n, int key)
{
    int lo = 0, hi = n - 1;
    while (lo <= hi) {
        int mid = (lo + hi) >> 1;
        if (v[mid] == key) return mid;
        if (v[mid] < key) lo = mid + 1; else hi = mid - 1;
    }
    return -1;
}

/* dono da linha de blocos bc: maior p com starts[p] <= bc */
static inline int owner_of(const int *starts, int P, int bc)
{
    int lo = 0, hi = P - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (starts[mid] <= bc) lo = mid; else hi = mid - 1;
    }
    return lo;
}

/* ------------------------------------------------------------------------- */
/* Partição                                                                    */
/* ------------------------------------------------------------------------- */
int dist_partition(const Csr *A, int b, int P, PartMode mode, int *starts)
{
    const int n = A->n, nb = (n + b - 1) / b;
    if (nb < P) return 1;
    int64_t *pre = malloc(((size_t)nb + 1) * sizeof(int64_t));
    pre[0] = 0;
    if (mode == PART_ROWS) {
        for (int k = 0; k < nb; k++) pre[k + 1] = k + 1;
    } else {
        int *stamp = malloc((size_t)nb * sizeof(int));
        for (int k = 0; k < nb; k++) stamp[k] = -1;
        for (int k = 0; k < nb; k++) {
            int64_t cnt = 0;
            for (int r = k * b; r < imin((k + 1) * b, n); r++)
                for (int64_t q = A->ptr[r]; q < A->ptr[r + 1]; q++) {
                    int bc = A->col[q] / b;
                    if (stamp[bc] != k) { stamp[bc] = k; cnt++; }
                }
            pre[k + 1] = pre[k] + cnt;
        }
        free(stamp);
    }
    const double total = (double)pre[nb];
    starts[0] = 0;
    starts[P] = nb;
    for (int p = 1; p < P; p++) {
        double target = total * p / P;
        int lo = starts[p - 1] + 1, hi = nb - (P - p);
        while (lo < hi) { /* primeiro k com pre[k] >= target */
            int mid = (lo + hi) >> 1;
            if ((double)pre[mid] >= target) hi = mid; else lo = mid + 1;
        }
        starts[p] = lo;
    }
    free(pre);
    return 0;
}

/* ------------------------------------------------------------------------- */
/* Distribuição das linhas                                                     */
/* ------------------------------------------------------------------------- */
int dist_scatter(Dist *D, const Csr *A, const double *bglob)
{
    const int b = D->b;
    D->rb0 = D->starts[D->rank];
    D->rb1 = D->starts[D->rank + 1];
    D->nbl = D->rb1 - D->rb0;
    D->m = (int64_t)D->nbl * b;
    int fail = 0;
    double *brecv = NULL;
    if (D->rank == 0) {
        for (int p = D->P - 1; p >= 0; p--) {
            int r0 = D->starts[p] * b, r1 = imin(D->starts[p + 1] * b, D->n);
            int64_t hdr[2] = {r1 - r0, A->ptr[r1] - A->ptr[r0]};
            if (hdr[1] >= INT_MAX) fail = 1;
            if (p != 0) {
                MPI_Send(hdr, 2, MPI_INT64_T, p, 1, D->comm);
                if (hdr[1] >= INT_MAX) continue;
                int64_t *ptr = malloc(((size_t)hdr[0] + 1) * sizeof(int64_t));
                for (int i = 0; i <= hdr[0]; i++) ptr[i] = A->ptr[r0 + i] - A->ptr[r0];
                MPI_Send(ptr, (int)hdr[0] + 1, MPI_INT64_T, p, 2, D->comm);
                free(ptr);
                MPI_Send(A->col + A->ptr[r0], (int)hdr[1], MPI_INT, p, 3, D->comm);
                MPI_Send(A->val + A->ptr[r0], (int)hdr[1], MPI_DOUBLE, p, 4, D->comm);
                MPI_Send(bglob + r0, (int)hdr[0], MPI_DOUBLE, p, 5, D->comm);
            } else {
                D->nrows = (int)hdr[0];
                D->L.n = D->nrows;
                D->L.nnz = hdr[1];
                D->L.ptr = malloc(((size_t)hdr[0] + 1) * sizeof(int64_t));
                for (int i = 0; i <= hdr[0]; i++) D->L.ptr[i] = A->ptr[r0 + i] - A->ptr[r0];
                D->L.col = malloc((size_t)hdr[1] * sizeof(int));
                D->L.val = malloc((size_t)hdr[1] * sizeof(double));
                memcpy(D->L.col, A->col + A->ptr[r0], (size_t)hdr[1] * sizeof(int));
                memcpy(D->L.val, A->val + A->ptr[r0], (size_t)hdr[1] * sizeof(double));
                brecv = malloc((size_t)hdr[0] * sizeof(double));
                memcpy(brecv, bglob + r0, (size_t)hdr[0] * sizeof(double));
            }
        }
    } else {
        int64_t hdr[2];
        MPI_Recv(hdr, 2, MPI_INT64_T, 0, 1, D->comm, MPI_STATUS_IGNORE);
        if (hdr[1] >= INT_MAX) {
            fail = 1;
        } else {
            D->nrows = (int)hdr[0];
            D->L.n = D->nrows;
            D->L.nnz = hdr[1];
            D->L.ptr = malloc(((size_t)hdr[0] + 1) * sizeof(int64_t));
            D->L.col = malloc((size_t)hdr[1] * sizeof(int));
            D->L.val = malloc((size_t)hdr[1] * sizeof(double));
            brecv = malloc((size_t)hdr[0] * sizeof(double));
            MPI_Recv(D->L.ptr, (int)hdr[0] + 1, MPI_INT64_T, 0, 2, D->comm, MPI_STATUS_IGNORE);
            MPI_Recv(D->L.col, (int)hdr[1], MPI_INT, 0, 3, D->comm, MPI_STATUS_IGNORE);
            MPI_Recv(D->L.val, (int)hdr[1], MPI_DOUBLE, 0, 4, D->comm, MPI_STATUS_IGNORE);
            MPI_Recv(brecv, (int)hdr[0], MPI_DOUBLE, 0, 5, D->comm, MPI_STATUS_IGNORE);
        }
    }
    MPI_Allreduce(MPI_IN_PLACE, &fail, 1, MPI_INT, MPI_MAX, D->comm);
    if (fail) { free(brecv); return 1; }
    /* b local com preenchimento (zeros), alocado e tocado pelas threads */
    D->bvec = malloc((size_t)D->m * sizeof(double));
    const int nrows = D->nrows;
    double *bv = D->bvec;
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < D->m; i++) bv[i] = i < nrows ? brecv[i] : 0.0;
    free(brecv);
    return 0;
}

/* ------------------------------------------------------------------------- */
/* Montagem do BELL local                                                      */
/* ------------------------------------------------------------------------- */
static void bell_alloc(Bell *A, int nbr, int b, int w, int *len)
{
    A->nbr = nbr;
    A->b = b;
    A->w = w;
    A->len = len;
    A->nblocks = 0;
    for (int i = 0; i < nbr; i++) A->nblocks += len[i];
    A->col = w ? malloc((size_t)nbr * w * sizeof(int)) : NULL;
    A->val = w ? malloc((size_t)nbr * w * b * b * sizeof(double)) : NULL;
}

int dist_build(Dist *D)
{
    const int b = D->b, bb = b * b, nbl = D->nbl, rb0 = D->rb0, rb1 = D->rb1, nb = D->nb;
    const int nrows = D->nrows;
    const Csr *L = &D->L;

    /* 1) blocos distintos por linha de blocos, separados em próprios e fantasmas */
    int *dlen = calloc((size_t)nbl, sizeof(int)), *olen = calloc((size_t)nbl, sizeof(int));
    int *gmap = malloc((size_t)nb * sizeof(int));
    unsigned char *isg = calloc((size_t)nb, 1);
    for (int k = 0; k < nb; k++) gmap[k] = -1;
    int64_t maxnz = 1;
    for (int i = 0; i < nbl; i++) {
        int r0 = i * b, r1 = imin(r0 + b, nrows);
        if (r1 > r0 && L->ptr[r1] - L->ptr[r0] > maxnz) maxnz = L->ptr[r1] - L->ptr[r0];
        for (int r = r0; r < r1; r++)
            for (int64_t q = L->ptr[r]; q < L->ptr[r + 1]; q++) {
                int bc = L->col[q] / b;
                if (gmap[bc] != i) {
                    gmap[bc] = i;
                    if (bc >= rb0 && bc < rb1) dlen[i]++;
                    else { olen[i]++; isg[bc] = 1; }
                }
            }
    }
    D->nghost = 0;
    for (int k = 0; k < nb; k++) D->nghost += isg[k];
    D->ghost = malloc((size_t)(D->nghost > 0 ? D->nghost : 1) * sizeof(int));
    for (int k = 0, g = 0; k < nb; k++) {
        gmap[k] = -1;
        if (isg[k]) { gmap[k] = g; D->ghost[g++] = k; }
    }
    free(isg);
    int wd = 0, wo = 0;
    for (int i = 0; i < nbl; i++) {
        if (dlen[i] > wd) wd = dlen[i];
        if (olen[i] > wo) wo = olen[i];
    }
    bell_alloc(&D->Ad, nbl, b, wd, dlen);
    bell_alloc(&D->Ao, nbl, b, wo, olen);
    D->dinv = malloc((size_t)D->m * sizeof(double));

    /* 2) preenche os blocos; cada thread inicializa (first touch) as linhas de
     *    blocos que calculará no SpMV (mesmo schedule static) */
    int bad_diag = 0;
    Bell *Ad = &D->Ad, *Ao = &D->Ao;
    double *dinv = D->dinv;
#pragma omp parallel reduction(+ : bad_diag)
    {
        int *bcs = malloc((size_t)maxnz * sizeof(int));
        int *dl = malloc((size_t)(wd > 0 ? wd : 1) * sizeof(int));
        int *ol = malloc((size_t)(wo > 0 ? wo : 1) * sizeof(int));
#pragma omp for schedule(static)
        for (int i = 0; i < nbl; i++) {
            int *dc = wd ? Ad->col + (size_t)i * wd : NULL;
            int *oc = wo ? Ao->col + (size_t)i * wo : NULL;
            double *dv = wd ? Ad->val + (size_t)i * wd * bb : NULL;
            double *ov = wo ? Ao->val + (size_t)i * wo * bb : NULL;
            if (wd) { memset(dc, 0, (size_t)wd * sizeof(int)); memset(dv, 0, (size_t)wd * bb * sizeof(double)); }
            if (wo) { memset(oc, 0, (size_t)wo * sizeof(int)); memset(ov, 0, (size_t)wo * bb * sizeof(double)); }
            const int r0 = i * b, r1 = imin(r0 + b, nrows);
            int cnt = 0;
            for (int r = r0; r < r1; r++)
                for (int64_t q = L->ptr[r]; q < L->ptr[r + 1]; q++) bcs[cnt++] = L->col[q] / b;
            qsort(bcs, (size_t)cnt, sizeof(int), int_cmp);
            int nd = 0, no = 0;
            for (int k = 0; k < cnt; k++) {
                if (k > 0 && bcs[k] == bcs[k - 1]) continue;
                if (bcs[k] >= rb0 && bcs[k] < rb1) dl[nd++] = bcs[k];
                else ol[no++] = bcs[k];
            }
            for (int k = 0; k < nd; k++) dc[k] = dl[k] - rb0;
            for (int k = 0; k < no; k++) oc[k] = gmap[ol[k]];
            for (int r = r0; r < r1; r++) {
                const int grow = rb0 * b + r;
                double diag = 0.0;
                for (int64_t q = L->ptr[r]; q < L->ptr[r + 1]; q++) {
                    const int c = L->col[q], bc = c / b;
                    const int off = (r - r0) * b + (c - bc * b);
                    if (c == grow) diag = L->val[q];
                    if (bc >= rb0 && bc < rb1) dv[(size_t)bsearch_int(dl, nd, bc) * bb + off] += L->val[q];
                    else ov[(size_t)bsearch_int(ol, no, bc) * bb + off] += L->val[q];
                }
                if (diag <= 0.0) bad_diag++;
                dinv[r] = diag > 0.0 ? 1.0 / diag : 1.0;
            }
            for (int r = (r1 > r0 ? r1 : r0); r < r0 + b; r++) dinv[r] = 1.0; /* preenchimento */
        }
        free(bcs);
        free(dl);
        free(ol);
    }
    free(gmap);
    D->kern = bell_kernel(b, D->o->kernel);
    return bad_diag > 0;
}

/* ------------------------------------------------------------------------- */
/* Halo                                                                        */
/* ------------------------------------------------------------------------- */
void dist_halo_setup(Dist *D)
{
    const int P = D->P, b = D->b;
    int *need = calloc((size_t)P, sizeof(int)), *give = calloc((size_t)P, sizeof(int));
    for (int g = 0; g < D->nghost; g++) need[owner_of(D->starts, P, D->ghost[g])]++;
    MPI_Alltoall(need, 1, MPI_INT, give, 1, MPI_INT, D->comm);

    int *sd = malloc((size_t)P * sizeof(int)), *rd = malloc((size_t)P * sizeof(int));
    int totreq = 0;
    D->nrecv = D->nsend = 0;
    for (int p = 0, s = 0; p < P; p++) {
        sd[p] = s;
        s += need[p];
        rd[p] = totreq;
        totreq += give[p];
        D->nrecv += need[p] > 0;
        D->nsend += give[p] > 0;
    }
    /* fantasmas estão ordenados e cada dono tem um intervalo contíguo de linhas de
     * blocos: os fantasmas de um mesmo dono são consecutivos (a partir de sd[p]) */
    int *reqidx = malloc((size_t)(totreq > 0 ? totreq : 1) * sizeof(int));
    MPI_Alltoallv(D->ghost, need, sd, MPI_INT, reqidx, give, rd, MPI_INT, D->comm);

    D->recv_rank = malloc((size_t)(D->nrecv + 1) * sizeof(int));
    D->recv_cnt = malloc((size_t)(D->nrecv + 1) * sizeof(int));
    D->recv_off = malloc((size_t)(D->nrecv + 1) * sizeof(int));
    D->send_rank = malloc((size_t)(D->nsend + 1) * sizeof(int));
    D->send_cnt = malloc((size_t)(D->nsend + 1) * sizeof(int));
    D->send_off = malloc((size_t)(D->nsend + 1) * sizeof(int));
    for (int p = 0, kr = 0, ks = 0; p < P; p++) {
        if (need[p]) { D->recv_rank[kr] = p; D->recv_cnt[kr] = need[p]; D->recv_off[kr] = sd[p]; kr++; }
        if (give[p]) { D->send_rank[ks] = p; D->send_cnt[ks] = give[p]; D->send_off[ks] = rd[p]; ks++; }
    }
    D->send_idx = reqidx;
    for (int k = 0; k < totreq; k++) D->send_idx[k] -= D->rb0; /* índice local */
    D->nsend_blocks = totreq;
    D->sendbuf = malloc((size_t)(totreq > 0 ? totreq : 1) * b * sizeof(double));
    D->xg = malloc((size_t)(D->nghost > 0 ? D->nghost : 1) * b * sizeof(double));
    D->req = malloc((size_t)(D->nrecv + D->nsend + 1) * sizeof(MPI_Request));
    free(need);
    free(give);
    free(sd);
    free(rd);

    if (D->o->comm == COMM_ALLGATHER) {
        D->ag_cnt = malloc((size_t)P * sizeof(int));
        D->ag_disp = malloc((size_t)P * sizeof(int));
        for (int p = 0; p < P; p++) {
            D->ag_cnt[p] = (D->starts[p + 1] - D->starts[p]) * b;
            D->ag_disp[p] = D->starts[p] * b;
        }
        D->xfull = malloc((size_t)D->nb * b * sizeof(double));
    }
}

static void halo_begin(Dist *D, const double *x)
{
    const int b = D->b;
    int nr = 0;
    for (int k = 0; k < D->nrecv; k++)
        MPI_Irecv(D->xg + (size_t)D->recv_off[k] * b, D->recv_cnt[k] * b, MPI_DOUBLE,
                  D->recv_rank[k], TAG_HALO, D->comm, &D->req[nr++]);
    for (int k = 0; k < D->nsend; k++) {
        double *buf = D->sendbuf + (size_t)D->send_off[k] * b;
        const int *idx = D->send_idx + D->send_off[k];
        for (int j = 0; j < D->send_cnt[k]; j++)
            memcpy(buf + (size_t)j * b, x + (size_t)idx[j] * b, (size_t)b * sizeof(double));
        MPI_Isend(buf, D->send_cnt[k] * b, MPI_DOUBLE, D->send_rank[k], TAG_HALO, D->comm,
                  &D->req[nr++]);
    }
}

double dist_spmv(Dist *D, const double *x, double *y, const double *dotv, Timers *tm)
{
    const int full = D->o->ell_full, b = D->b;
    const Bell *Ao = D->Ao.w > 0 ? &D->Ao : NULL;
    double t, dot;
    if (D->o->comm == COMM_ALLGATHER && D->P > 1) {
        t = MPI_Wtime();
        MPI_Allgatherv(x, D->ag_cnt[D->rank], MPI_DOUBLE, D->xfull, D->ag_cnt, D->ag_disp,
                       MPI_DOUBLE, D->comm);
        for (int g = 0; g < D->nghost; g++)
            memcpy(D->xg + (size_t)g * b, D->xfull + (size_t)D->ghost[g] * b,
                   (size_t)b * sizeof(double));
        tm->halo += MPI_Wtime() - t;
        t = MPI_Wtime();
        dot = D->kern(&D->Ad, x, Ao, D->xg, y, 0, full, dotv);
        tm->spmv += MPI_Wtime() - t;
        return dot;
    }
    const int nreq = D->nrecv + D->nsend;
    t = MPI_Wtime();
    halo_begin(D, x);
    tm->halo += MPI_Wtime() - t;
    if (D->o->overlap && Ao) {
        /* parte própria enquanto o halo chega; depois a parte fantasma */
        t = MPI_Wtime();
        D->kern(&D->Ad, x, NULL, NULL, y, 0, full, NULL);
        tm->spmv += MPI_Wtime() - t;
        t = MPI_Wtime();
        MPI_Waitall(nreq, D->req, MPI_STATUSES_IGNORE);
        tm->halo += MPI_Wtime() - t;
        t = MPI_Wtime();
        dot = D->kern(Ao, D->xg, NULL, NULL, y, 1, full, dotv);
        tm->spmv += MPI_Wtime() - t;
    } else {
        /* sem sobreposição: espera o halo e faz as duas partes numa só passada */
        t = MPI_Wtime();
        MPI_Waitall(nreq, D->req, MPI_STATUSES_IGNORE);
        tm->halo += MPI_Wtime() - t;
        t = MPI_Wtime();
        dot = D->kern(&D->Ad, x, Ao, D->xg, y, 0, full, dotv);
        tm->spmv += MPI_Wtime() - t;
    }
    return dot;
}

void dist_free(Dist *D)
{
    csr_free(&D->L);
    bell_free(&D->Ad);
    bell_free(&D->Ao);
    free(D->bvec);
    free(D->dinv);
    free(D->ghost);
    free(D->xg);
    free(D->recv_rank);
    free(D->recv_cnt);
    free(D->recv_off);
    free(D->send_rank);
    free(D->send_cnt);
    free(D->send_off);
    free(D->send_idx);
    free(D->sendbuf);
    free(D->req);
    free(D->ag_cnt);
    free(D->ag_disp);
    free(D->xfull);
    free(D->starts);
}
