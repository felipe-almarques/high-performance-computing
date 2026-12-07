#define _FILE_OFFSET_BITS 64
#define _POSIX_C_SOURCE 200809L
#include "matrix.h"

#include <ctype.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>

#ifdef _OPENMP
#include <omp.h>
#endif

/* ------------------------------------------------------------------------- */
/* COO                                                                         */
/* ------------------------------------------------------------------------- */
static int coo_alloc(Coo *A, int n, int64_t cap)
{
    A->n = n;
    A->nnz = 0;
    A->cap = cap;
    A->row = malloc((size_t)cap * sizeof(int));
    A->col = malloc((size_t)cap * sizeof(int));
    A->val = malloc((size_t)cap * sizeof(double));
    return !(A->row && A->col && A->val);
}

static inline void coo_push(Coo *A, int i, int j, double v)
{
    A->row[A->nnz] = i;
    A->col[A->nnz] = j;
    A->val[A->nnz] = v;
    A->nnz++;
}

void coo_free(Coo *A)
{
    free(A->row);
    free(A->col);
    free(A->val);
    memset(A, 0, sizeof(*A));
}

/* ------------------------------------------------------------------------- */
/* Leitura Matrix Market                                                       */
/* ------------------------------------------------------------------------- */
static void lower_str(char *s)
{
    for (; *s; s++) *s = (char)tolower((unsigned char)*s);
}

/* Inteiro sem sinal a partir de p; retorna -1 se não houver dígitos. */
static inline long long parse_index(char **pp)
{
    char *p = *pp;
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
    if (*p < '0' || *p > '9') { *pp = p; return -1; }
    long long v = 0;
    while (*p >= '0' && *p <= '9') v = v * 10 + (*p++ - '0');
    *pp = p;
    return v;
}

int mtx_read(const char *path, Coo *A, MatInfo *info, char *err, size_t errlen)
{
    memset(A, 0, sizeof(*A));
    memset(info, 0, sizeof(*info));
    FILE *f = fopen(path, "rb");
    if (!f) { snprintf(err, errlen, "não foi possível abrir %s", path); return 1; }

    char line[4096], banner[64], object[64], format[64], field[64], symm[64];
    if (!fgets(line, sizeof(line), f) ||
        sscanf(line, "%63s %63s %63s %63s %63s", banner, object, format, field, symm) != 5) {
        snprintf(err, errlen, "%s: cabeçalho Matrix Market inválido", path);
        fclose(f);
        return 1;
    }
    lower_str(banner); lower_str(object); lower_str(format); lower_str(field); lower_str(symm);
    if (strcmp(banner, "%%matrixmarket") != 0 || strcmp(object, "matrix") != 0) {
        snprintf(err, errlen, "%s: não é um arquivo Matrix Market", path);
        fclose(f);
        return 1;
    }
    if (strcmp(format, "coordinate") != 0) {
        snprintf(err, errlen, "%s: formato '%s' não suportado (só coordinate)", path, format);
        fclose(f);
        return 1;
    }
    int pattern = strcmp(field, "pattern") == 0;
    if (!pattern && strcmp(field, "real") != 0 && strcmp(field, "double") != 0 &&
        strcmp(field, "integer") != 0) {
        snprintf(err, errlen, "%s: tipo '%s' não suportado (real, integer ou pattern)", path, field);
        fclose(f);
        return 1;
    }
    int sym = strcmp(symm, "symmetric") == 0;
    if (!sym && strcmp(symm, "general") != 0) {
        snprintf(err, errlen, "%s: simetria '%s' não suportada (general ou symmetric)", path, symm);
        fclose(f);
        return 1;
    }
    snprintf(info->field, sizeof(info->field), "%.15s", field);
    snprintf(info->symmetry, sizeof(info->symmetry), "%.15s", symm);

    /* comentários e linha de tamanhos */
    do {
        if (!fgets(line, sizeof(line), f)) {
            snprintf(err, errlen, "%s: arquivo termina antes da linha de tamanhos", path);
            fclose(f);
            return 1;
        }
    } while (line[0] == '%' || strspn(line, " \t\r\n") == strlen(line));
    long long M, N, L;
    if (sscanf(line, "%lld %lld %lld", &M, &N, &L) != 3 || M <= 0 || L < 0) {
        snprintf(err, errlen, "%s: linha de tamanhos inválida", path);
        fclose(f);
        return 1;
    }
    if (M != N || M >= INT_MAX) {
        snprintf(err, errlen, "%s: a matriz deve ser quadrada (%lld x %lld)", path, M, N);
        fclose(f);
        return 1;
    }

    /* lê o restante do arquivo de uma vez e interpreta em memória */
    off_t start = ftello(f);
    fseeko(f, 0, SEEK_END);
    off_t end = ftello(f);
    fseeko(f, start, SEEK_SET);
    size_t size = (size_t)(end - start);
    char *buf = malloc(size + 1);
    if (!buf || fread(buf, 1, size, f) != size) {
        snprintf(err, errlen, "%s: erro de leitura", path);
        free(buf);
        fclose(f);
        return 1;
    }
    buf[size] = '\0';
    fclose(f);

    if (coo_alloc(A, (int)M, sym ? 2 * L : L)) {
        snprintf(err, errlen, "sem memória para %lld entradas", L);
        free(buf);
        return 1;
    }
    char *p = buf;
    for (long long e = 0; e < L; e++) {
        long long i = parse_index(&p), j = parse_index(&p);
        double v = 1.0;
        if (i < 0 || j < 0) {
            snprintf(err, errlen, "%s: entrada %lld ilegível ou arquivo truncado", path, e + 1);
            free(buf);
            coo_free(A);
            return 1;
        }
        if (!pattern) {
            char *q;
            v = strtod(p, &q);
            if (q == p) {
                snprintf(err, errlen, "%s: valor da entrada %lld ilegível", path, e + 1);
                free(buf);
                coo_free(A);
                return 1;
            }
            p = q;
        }
        if (i < 1 || i > M || j < 1 || j > M) {
            snprintf(err, errlen, "%s: índice fora da matriz na entrada %lld", path, e + 1);
            free(buf);
            coo_free(A);
            return 1;
        }
        int ii = (int)(i - 1), jj = (int)(j - 1);
        if (ii == jj) info->diag++;
        else if (ii > jj) info->lower++;
        else info->upper++;
        coo_push(A, ii, jj, v);
        if (sym && ii != jj) coo_push(A, jj, ii, v); /* espelha a metade ausente */
    }
    free(buf);
    info->entries = L;
    if (sym && info->lower > 0 && info->upper > 0) {
        snprintf(err, errlen,
                 "%s: arquivo 'symmetric' com entradas nas duas metades (%lld abaixo e %lld "
                 "acima da diagonal); o formato guarda só uma delas",
                 path, (long long)info->lower, (long long)info->upper);
        coo_free(A);
        return 1;
    }
    return 0;
}

/* ------------------------------------------------------------------------- */
/* Geradores                                                                   */
/* ------------------------------------------------------------------------- */
int gen_matrix(const char *spec, Coo *A, MatInfo *info, char *err, size_t errlen)
{
    memset(info, 0, sizeof(*info));
    snprintf(info->field, sizeof(info->field), "gerada");
    snprintf(info->symmetry, sizeof(info->symmetry), "general");
    char kind[32];
    long m;
    if (sscanf(spec, "gen:%31[^:]:%ld", kind, &m) != 2 || m < 2) {
        snprintf(err, errlen, "especificação inválida: %s", spec);
        return 1;
    }
    if (strcmp(kind, "poisson2d") == 0) {
        long n = m * m;
        if (coo_alloc(A, (int)n, 5 * n)) goto nomem;
        for (long i = 0; i < m; i++)
            for (long j = 0; j < m; j++) {
                int r = (int)(i * m + j);
                if (i > 0) coo_push(A, r, r - (int)m, -1.0);
                if (j > 0) coo_push(A, r, r - 1, -1.0);
                coo_push(A, r, r, 4.0);
                if (j < m - 1) coo_push(A, r, r + 1, -1.0);
                if (i < m - 1) coo_push(A, r, r + (int)m, -1.0);
            }
    } else if (strcmp(kind, "poisson3d") == 0 || strcmp(kind, "elast3d") == 0) {
        /* Laplaciano 3D de 7 pontos (Dirichlet). Em elast3d, cada nó tem 3 graus
         * de liberdade acoplados por C (SPD): A = L (x) C, também SPD, com
         * blocos 3x3 densos naturais (numeração nó a nó). */
        static const double C[3][3] = {{4.0, 1.0, 0.5}, {1.0, 4.0, 1.0}, {0.5, 1.0, 4.0}};
        int dof = strcmp(kind, "elast3d") == 0 ? 3 : 1;
        long nodes = m * m * m, n = nodes * dof;
        if (n >= INT_MAX) { snprintf(err, errlen, "matriz grande demais"); return 1; }
        if (coo_alloc(A, (int)n, 7 * nodes * dof * dof)) goto nomem;
        const long off[7][3] = {{-1, 0, 0}, {0, -1, 0}, {0, 0, -1}, {0, 0, 0},
                                {0, 0, 1},  {0, 1, 0},  {1, 0, 0}};
        for (long i = 0; i < m; i++)
            for (long j = 0; j < m; j++)
                for (long k = 0; k < m; k++) {
                    long p = (i * m + j) * m + k;
                    for (int s = 0; s < 7; s++) {
                        long ii = i + off[s][0], jj = j + off[s][1], kk = k + off[s][2];
                        if (ii < 0 || jj < 0 || kk < 0 || ii >= m || jj >= m || kk >= m) continue;
                        long q = (ii * m + jj) * m + kk;
                        double l = (q == p) ? 6.0 : -1.0;
                        for (int d = 0; d < dof; d++)
                            for (int e = 0; e < dof; e++)
                                coo_push(A, (int)(p * dof + d), (int)(q * dof + e),
                                         dof == 1 ? l : l * C[d][e]);
                    }
                }
    } else {
        snprintf(err, errlen, "gerador desconhecido: %s (poisson2d, poisson3d, elast3d)", kind);
        return 1;
    }
    info->entries = A->nnz;
    return 0;
nomem:
    snprintf(err, errlen, "sem memória para gerar %s", spec);
    return 1;
}

/* ------------------------------------------------------------------------- */
/* COO -> CSR                                                                  */
/* ------------------------------------------------------------------------- */
typedef struct { int c; double v; } Pair;

static int pair_cmp(const void *a, const void *b)
{
    int x = ((const Pair *)a)->c, y = ((const Pair *)b)->c;
    return (x > y) - (x < y);
}

void coo_to_csr(const Coo *A, Csr *C)
{
    const int n = A->n;
    const int64_t nnz = A->nnz;
    int64_t *start = calloc((size_t)n + 1, sizeof(int64_t));
    for (int64_t k = 0; k < nnz; k++) start[A->row[k] + 1]++;
    for (int i = 0; i < n; i++) start[i + 1] += start[i];
    int *col = malloc((size_t)nnz * sizeof(int));
    double *val = malloc((size_t)nnz * sizeof(double));
    int64_t *pos = malloc((size_t)n * sizeof(int64_t));
    memcpy(pos, start, (size_t)n * sizeof(int64_t));
    for (int64_t k = 0; k < nnz; k++) {
        int64_t q = pos[A->row[k]]++;
        col[q] = A->col[k];
        val[q] = A->val[k];
    }
    free(pos);

    /* ordena cada linha pela coluna e soma entradas repetidas */
    int64_t *len = malloc((size_t)n * sizeof(int64_t));
#pragma omp parallel
    {
        Pair *tmp = NULL;
        int64_t tcap = 0;
#pragma omp for schedule(dynamic, 512)
        for (int i = 0; i < n; i++) {
            int64_t s = start[i], e = start[i + 1], m = e - s;
            if (m <= 32) { /* inserção */
                for (int64_t a = s + 1; a < e; a++) {
                    int c = col[a];
                    double v = val[a];
                    int64_t b = a - 1;
                    while (b >= s && col[b] > c) { col[b + 1] = col[b]; val[b + 1] = val[b]; b--; }
                    col[b + 1] = c;
                    val[b + 1] = v;
                }
            } else {
                if (m > tcap) { free(tmp); tcap = m; tmp = malloc((size_t)m * sizeof(Pair)); }
                for (int64_t a = 0; a < m; a++) { tmp[a].c = col[s + a]; tmp[a].v = val[s + a]; }
                qsort(tmp, (size_t)m, sizeof(Pair), pair_cmp);
                for (int64_t a = 0; a < m; a++) { col[s + a] = tmp[a].c; val[s + a] = tmp[a].v; }
            }
            int64_t w = s;
            for (int64_t q = s; q < e; q++) {
                if (w > s && col[w - 1] == col[q]) val[w - 1] += val[q];
                else { col[w] = col[q]; val[w] = val[q]; w++; }
            }
            len[i] = w - s;
        }
        free(tmp);
    }
    C->n = n;
    C->ptr = malloc(((size_t)n + 1) * sizeof(int64_t));
    C->ptr[0] = 0;
    for (int i = 0; i < n; i++) C->ptr[i + 1] = C->ptr[i] + len[i];
    C->nnz = C->ptr[n];
    if (C->nnz != nnz) { /* havia duplicatas: compacta (destino <= origem) */
        for (int i = 0; i < n; i++) {
            memmove(col + C->ptr[i], col + start[i], (size_t)len[i] * sizeof(int));
            memmove(val + C->ptr[i], val + start[i], (size_t)len[i] * sizeof(double));
        }
    }
    C->col = col;
    C->val = val;
    free(len);
    free(start);
}

void csr_free(Csr *C)
{
    free(C->ptr);
    free(C->col);
    free(C->val);
    memset(C, 0, sizeof(*C));
}

void csr_spmv(const Csr *A, const double *x, double *y)
{
#pragma omp parallel for schedule(static)
    for (int i = 0; i < A->n; i++) {
        double s = 0.0;
        for (int64_t q = A->ptr[i]; q < A->ptr[i + 1]; q++) s += A->val[q] * x[A->col[q]];
        y[i] = s;
    }
}

int64_t csr_check_symmetry(const Csr *A, double *maxdiff)
{
    int64_t missing = 0;
    double md = 0.0;
#pragma omp parallel for schedule(dynamic, 512) reduction(+ : missing) reduction(max : md)
    for (int i = 0; i < A->n; i++) {
        for (int64_t q = A->ptr[i]; q < A->ptr[i + 1]; q++) {
            int j = A->col[q];
            if (j == i) continue;
            int64_t lo = A->ptr[j], hi = A->ptr[j + 1] - 1, f = -1;
            while (lo <= hi) {
                int64_t mid = (lo + hi) / 2;
                if (A->col[mid] == i) { f = mid; break; }
                if (A->col[mid] < i) lo = mid + 1; else hi = mid - 1;
            }
            if (f < 0) { missing++; continue; }
            double a = A->val[q], b = A->val[f];
            double s = fmax(fabs(a), fabs(b));
            if (s > 0) md = fmax(md, fabs(a - b) / s);
        }
    }
    *maxdiff = md;
    return missing;
}
