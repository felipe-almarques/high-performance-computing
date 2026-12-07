/*
 * Matrizes globais (só no processo 0): leitura Matrix Market, geradores,
 * conversão COO -> CSR e SpMV de referência em CSR.
 */
#ifndef MATRIX_H
#define MATRIX_H

#include <stddef.h>
#include <stdint.h>

/* Coordenadas (triplas), índices base 0. Matriz quadrada n x n. */
typedef struct {
    int n;
    int64_t nnz, cap;
    int *row, *col;
    double *val;
} Coo;

/* CSR com colunas ordenadas e sem duplicatas. */
typedef struct {
    int n;
    int64_t nnz;
    int64_t *ptr;   /* n + 1 */
    int *col;
    double *val;
} Csr;

/* Informações do arquivo lido, para o relatório. */
typedef struct {
    char field[16];       /* real | integer | pattern | gerada */
    char symmetry[16];    /* symmetric | general */
    int64_t entries;      /* entradas armazenadas no arquivo */
    int64_t lower, upper, diag;  /* entradas abaixo / acima / na diagonal */
} MatInfo;

/* Lê um arquivo .mtx (coordinate; real, integer ou pattern; general ou
 * symmetric). Nos arquivos simétricos, que guardam só uma das metades
 * (a inferior, pelo padrão, ou a superior), cada entrada fora da diagonal é
 * espelhada. Retorna 0 se ok; em caso de erro, escreve a mensagem em err. */
int mtx_read(const char *path, Coo *A, MatInfo *info, char *err, size_t errlen);

/* gen:poisson2d:M, gen:poisson3d:M ou gen:elast3d:M (matriz completa). */
int gen_matrix(const char *spec, Coo *A, MatInfo *info, char *err, size_t errlen);

void coo_free(Coo *A);

/* Ordena por linha e coluna e soma entradas repetidas. */
void coo_to_csr(const Coo *A, Csr *C);
void csr_free(Csr *C);

/* y = A x (OpenMP). */
void csr_spmv(const Csr *A, const double *x, double *y);

/* Verifica se A == A^T. Retorna o número de entradas sem par simétrico e
 * a maior diferença relativa entre a_ij e a_ji. */
int64_t csr_check_symmetry(const Csr *A, double *maxdiff);

#endif
