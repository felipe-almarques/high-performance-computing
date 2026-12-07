/*
 * Reverse Cuthill-McKee no grafo de blocos (ver reorder.h).
 */
#include "reorder.h"

#include <stdlib.h>
#include <string.h>

static const int *g_deg; /* grau usado na ordenação dos vizinhos (só no processo 0) */

static int by_degree(const void *a, const void *b)
{
    const int u = *(const int *)a, v = *(const int *)b;
    if (g_deg[u] != g_deg[v]) return g_deg[u] < g_deg[v] ? -1 : 1;
    return (u > v) - (u < v);
}

/* Grafo de blocos sem laços: xadj/adj no formato CSR. */
static void block_graph(const Csr *A, int b, int nb, int64_t **xadj_out, int **adj_out)
{
    int *stamp = malloc((size_t)nb * sizeof(int));
    int64_t *xadj = malloc(((size_t)nb + 1) * sizeof(int64_t));
    for (int pass = 0; pass < 2; pass++) {
        int *adj = pass ? *adj_out : NULL;
        for (int j = 0; j < nb; j++) stamp[j] = -1;
        xadj[0] = 0;
        int64_t pos = 0;
        for (int I = 0; I < nb; I++) {
            const int r1 = (I + 1) * b < A->n ? (I + 1) * b : A->n;
            for (int r = I * b; r < r1; r++)
                for (int64_t k = A->ptr[r]; k < A->ptr[r + 1]; k++) {
                    const int J = A->col[k] / b;
                    if (J != I && stamp[J] != I) {
                        stamp[J] = I;
                        if (pass) adj[pos] = J;
                        pos++;
                    }
                }
            xadj[I + 1] = pos;
        }
        if (!pass) *adj_out = malloc((size_t)(pos > 0 ? pos : 1) * sizeof(int));
    }
    free(stamp);
    *xadj_out = xadj;
}

/* BFS a partir de root só para medir níveis; devolve a excentricidade e, em
 * *far, o nó de menor grau no último nível. level[] volta a -1 ao final. */
static int bfs_ecc(const int64_t *xadj, const int *adj, const int *deg, int root, int *level,
                   int *queue, int *far)
{
    int head = 0, tail = 0;
    queue[tail++] = root;
    level[root] = 0;
    while (head < tail) {
        const int v = queue[head++];
        for (int64_t k = xadj[v]; k < xadj[v + 1]; k++) {
            const int w = adj[k];
            if (level[w] < 0) {
                level[w] = level[v] + 1;
                queue[tail++] = w;
            }
        }
    }
    const int ecc = level[queue[tail - 1]];
    int best = queue[tail - 1];
    for (int i = tail - 1; i >= 0 && level[queue[i]] == ecc; i--)
        if (deg[queue[i]] < deg[best]) best = queue[i];
    for (int i = 0; i < tail; i++) level[queue[i]] = -1;
    *far = best;
    return ecc;
}

void rcm_block_perm(const Csr *A, int b, int *perm)
{
    const int n = A->n, nb = (n + b - 1) / b;
    int64_t *xadj;
    int *adj;
    block_graph(A, b, nb, &xadj, &adj);
    int *deg = malloc((size_t)nb * sizeof(int));
    for (int I = 0; I < nb; I++) deg[I] = (int)(xadj[I + 1] - xadj[I]);
    int *order = malloc((size_t)nb * sizeof(int));
    int *level = malloc((size_t)nb * sizeof(int));
    int *queue = malloc((size_t)nb * sizeof(int));
    char *done = calloc((size_t)nb, 1);
    for (int I = 0; I < nb; I++) level[I] = -1;
    g_deg = deg;

    int head = 0;
    for (int s = 0; s < nb; s++) {
        if (done[s]) continue;
        /* nó pseudo-periférico (George e Liu): repete a BFS a partir do nó de
         * menor grau do último nível enquanto a excentricidade cresce */
        int root = s, far, ecc = bfs_ecc(xadj, adj, deg, s, level, queue, &far);
        for (int it = 0; it < 8; it++) {
            int far2;
            const int e2 = bfs_ecc(xadj, adj, deg, far, level, queue, &far2);
            if (e2 <= ecc) break;
            root = far;
            ecc = e2;
            far = far2;
        }
        if (deg[far] < deg[root]) root = far;
        /* Cuthill-McKee: BFS visitando os vizinhos em ordem crescente de grau */
        int qb = head;
        order[head++] = root;
        done[root] = 1;
        while (qb < head) {
            const int v = order[qb++];
            const int first = head;
            for (int64_t k = xadj[v]; k < xadj[v + 1]; k++) {
                const int w = adj[k];
                if (!done[w]) {
                    done[w] = 1;
                    order[head++] = w;
                }
            }
            if (head - first > 1) qsort(order + first, (size_t)(head - first), sizeof(int), by_degree);
        }
    }
    /* reverso; o bloco incompleto (se houver) vai para o fim */
    const int partial = (n % b) ? nb - 1 : -1;
    int pos = 0;
    for (int i = nb - 1; i >= 0; i--)
        if (order[i] != partial) {
            const int I = order[i];
            const int r1 = (I + 1) * b < n ? (I + 1) * b : n;
            for (int r = I * b; r < r1; r++) perm[pos++] = r;
        }
    if (partial >= 0)
        for (int r = partial * b; r < n; r++) perm[pos++] = r;

    free(xadj);
    free(adj);
    free(deg);
    free(order);
    free(level);
    free(queue);
    free(done);
}

typedef struct {
    int c;
    double v;
} Entry;

static int entry_cmp(const void *a, const void *b)
{
    const int x = ((const Entry *)a)->c, y = ((const Entry *)b)->c;
    return (x > y) - (x < y);
}

static void sort_row(int *col, double *val, int64_t len)
{
    if (len > 32) {
        Entry *e = malloc((size_t)len * sizeof(Entry));
        for (int64_t i = 0; i < len; i++) e[i] = (Entry){col[i], val[i]};
        qsort(e, (size_t)len, sizeof(Entry), entry_cmp);
        for (int64_t i = 0; i < len; i++) {
            col[i] = e[i].c;
            val[i] = e[i].v;
        }
        free(e);
        return;
    }
    for (int64_t i = 1; i < len; i++) {
        const int c = col[i];
        const double v = val[i];
        int64_t j = i - 1;
        while (j >= 0 && col[j] > c) {
            col[j + 1] = col[j];
            val[j + 1] = val[j];
            j--;
        }
        col[j + 1] = c;
        val[j + 1] = v;
    }
}

void csr_permute(const Csr *A, const int *perm, Csr *B)
{
    const int n = A->n;
    int *iperm = malloc((size_t)n * sizeof(int));
    for (int i = 0; i < n; i++) iperm[perm[i]] = i;
    B->n = n;
    B->nnz = A->nnz;
    B->ptr = malloc(((size_t)n + 1) * sizeof(int64_t));
    B->col = malloc((size_t)A->nnz * sizeof(int));
    B->val = malloc((size_t)A->nnz * sizeof(double));
    B->ptr[0] = 0;
    for (int i = 0; i < n; i++) B->ptr[i + 1] = B->ptr[i] + (A->ptr[perm[i] + 1] - A->ptr[perm[i]]);
#pragma omp parallel for schedule(dynamic, 256)
    for (int i = 0; i < n; i++) {
        const int64_t s = A->ptr[perm[i]], len = A->ptr[perm[i] + 1] - s;
        int *c = B->col + B->ptr[i];
        double *v = B->val + B->ptr[i];
        for (int64_t k = 0; k < len; k++) {
            c[k] = iperm[A->col[s + k]];
            v[k] = A->val[s + k];
        }
        sort_row(c, v, len);
    }
    free(iperm);
}

int64_t csr_block_bandwidth(const Csr *A, int b)
{
    int64_t bw = 0;
#pragma omp parallel for schedule(static) reduction(max : bw)
    for (int r = 0; r < A->n; r++)
        for (int64_t k = A->ptr[r]; k < A->ptr[r + 1]; k++) {
            const int64_t d = (int64_t)(r / b) - A->col[k] / b;
            if (d > bw) bw = d;
            if (-d > bw) bw = -d;
        }
    return bw;
}
