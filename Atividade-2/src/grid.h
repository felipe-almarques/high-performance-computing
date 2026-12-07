/**
 * @file grid.h
 * @brief Grade 2D de processos e distribuição das matrizes em blocos.
 *
 * Com p = pr x pc processos, a matriz N x N é dividida em pr faixas de linhas e
 * pc faixas de colunas; o processo (r, c) guarda o bloco (faixa r, faixa c) de
 * A, B e C. As faixas têm tamanhos que diferem de no máximo 1, então N não
 * precisa ser múltiplo de pr nem de pc.
 */
#ifndef MATMUL_GRID_H
#define MATMUL_GRID_H

#include <mpi.h>

typedef struct {
    MPI_Comm comm;      /**< comunicador cartesiano 2D                         */
    MPI_Comm row_comm;  /**< processos da mesma linha (rank = coluna)          */
    MPI_Comm col_comm;  /**< processos da mesma coluna (rank = linha)          */
    int rank, size;
    int pr, pc;         /**< dimensões da grade                                */
    int myrow, mycol;   /**< coordenadas deste processo                        */
    int nodes;          /**< número de nós distintos                           */
    int ppn_max;        /**< máximo de processos em um mesmo nó                */
} Grid;

/** Tamanho da parte i quando n elementos são divididos em q partes. */
static inline int part_size(int n, int q, int i) { return n / q + (i < n % q); }

/** Índice global do primeiro elemento da parte i. */
static inline int part_start(int n, int q, int i)
{
    return i * (n / q) + (i < n % q ? i : n % q);
}

/** Parte que contém o índice global g. */
static inline int part_owner(int n, int q, int g)
{
    int b = n / q, r = n % q, t = r * (b + 1);
    return g < t ? g / (b + 1) : r + (g - t) / b;
}

/**
 * Cria a grade sobre MPI_COMM_WORLD. Se pr/pc forem 0, usa MPI_Dims_create
 * (grade o mais quadrada possível). A ordem dos ranks é preservada: processos
 * consecutivos (em geral do mesmo nó) ficam na mesma linha da grade.
 * Retorna != 0 se pr * pc != número de processos.
 */
int grid_create(Grid *g, int pr, int pc);
void grid_free(Grid *g);

#endif
