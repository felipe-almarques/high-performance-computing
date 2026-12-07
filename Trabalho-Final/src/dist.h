/*
 * Distribuição da matriz entre os processos MPI e SpMV distribuído.
 *
 * Partição 1D por linhas de blocos contíguas: o processo p fica com as linhas
 * de blocos [starts[p], starts[p+1]) e com as entradas correspondentes dos
 * vetores. A matriz local é guardada em duas partes BELL:
 *   Ad - blocos cujas colunas pertencem ao próprio processo (índice local);
 *   Ao - blocos de colunas de outros processos ("fantasmas"), indexados na
 *        lista ordenada de blocos fantasmas xg.
 * No SpMV, só os blocos de x que aparecem em Ao são trocados (halo), com
 * mensagens ponto a ponto para os vizinhos; a parte Ad pode ser calculada
 * enquanto as mensagens estão em trânsito.
 */
#ifndef DIST_H
#define DIST_H

#include <mpi.h>
#include <stdint.h>

#include "bell.h"
#include "matrix.h"
#include "options.h"

typedef struct {
    double spmv;  /* kernels BELL */
    double halo;  /* empacotar, enviar e esperar o halo (ou Allgatherv) */
    double red;   /* MPI_Allreduce dos produtos internos */
    double vec;   /* operações vetoriais (axpy + produtos internos locais) */
} Timers;

typedef struct {
    MPI_Comm comm;
    int rank, P;
    const Options *o;
    int n, b, nb;         /* ordem, bloco, linhas de blocos globais */
    int64_t nnz;          /* não nulos globais */
    int *starts;          /* P + 1 */
    int rb0, rb1, nbl;    /* minhas linhas de blocos */
    int nrows;            /* minhas linhas reais */
    int64_t m;            /* nbl * b: tamanho dos vetores locais (com preenchimento) */
    Csr L;                /* minhas linhas em CSR (colunas globais); só durante a montagem */
    double *bvec;         /* lado direito local (m) */
    Bell Ad, Ao;
    BellKernel kern;
    double *dinv;         /* 1 / a_ii (Jacobi); 1 nas linhas de preenchimento */
    /* halo */
    int nghost;           /* blocos fantasmas */
    int *ghost;           /* suas linhas de blocos globais, em ordem crescente */
    double *xg;           /* nghost * b valores recebidos */
    int nrecv, *recv_rank, *recv_cnt, *recv_off;
    int nsend, *send_rank, *send_cnt, *send_off, *send_idx;
    int64_t nsend_blocks;
    double *sendbuf;
    MPI_Request *req;
    /* --comm allgather */
    int *ag_cnt, *ag_disp;
    double *xfull;
} Dist;

/* Processo 0: divide as nb linhas de blocos em P intervalos contíguos com o
 * mesmo número de linhas (PART_ROWS) ou de blocos não nulos (PART_BLOCKS). */
int dist_partition(const Csr *A, int b, int P, PartMode mode, int *starts);

/* Envia a cada processo suas linhas (CSR) e o trecho de b. A e bglob só são
 * lidos no processo 0. starts, n, nnz e b devem estar preenchidos. */
int dist_scatter(Dist *D, const Csr *A, const double *bglob);

/* Monta Ad, Ao, a diagonal inversa e a lista de fantasmas (local). Retorna
 * != 0 se alguma diagonal for <= 0 (matriz não é SPD). */
int dist_build(Dist *D);

/* Define as mensagens do halo (coletivo). */
void dist_halo_setup(Dist *D);

/* y = A x (vetores locais de tamanho m). Se dotv != NULL, devolve o
 * produto interno LOCAL <dotv, y>, sem redução. */
double dist_spmv(Dist *D, const double *x, double *y, const double *dotv, Timers *tm);

void dist_free(Dist *D);

#endif
