/**
 * @file summa.h
 * @brief Multiplicação distribuída C = A * B pelo algoritmo SUMMA
 *        (Scalable Universal Matrix Multiplication Algorithm, van de Geijn & Watts, 1997).
 *
 * A dimensão k é percorrida em painéis de largura até b. A cada passo:
 *   1. a coluna de processos dona das colunas k..k+kb de A envia (MPI_Bcast) o
 *      painel A(:, k:k+kb) aos demais processos da mesma linha da grade;
 *   2. a linha de processos dona das linhas k..k+kb de B envia o painel
 *      B(k:k+kb, :) aos demais processos da mesma coluna;
 *   3. cada processo faz C_local += A_painel * B_painel (kernel em blocos ou BLAS).
 * Um painel nunca cruza a fronteira entre dois donos, por isso kb <= b.
 */
#ifndef MATMUL_SUMMA_H
#define MATMUL_SUMMA_H

#include "grid.h"

typedef enum { KERNEL_BLOCKED, KERNEL_BLAS } KernelKind;

/** Tempos acumulados de um processo durante uma multiplicação. */
typedef struct {
    double comm; /**< empacotamento + MPI_Bcast dos painéis (inclui espera) */
    double comp; /**< multiplicações locais                                 */
} SummaTimes;

/** Buffers de trabalho para os painéis recebidos (alocados uma vez). */
typedef struct {
    float *a_panel; /**< m_local x b */
    float *b_panel; /**< b x n_local */
} SummaWork;

void summa_work_alloc(SummaWork *w, const Grid *g, int n, int b);
void summa_work_free(SummaWork *w);

/**
 * C_local += A * B. A_local (m_loc x kA_loc), B_local (kB_loc x n_loc) e C_local
 * (m_loc x n_loc) são os blocos deste processo, row-major e contíguos.
 */
void summa_multiply(const Grid *g, int n, int b, KernelKind kernel, const float *A_local,
                    const float *B_local, float *C_local, SummaWork *w, SummaTimes *t);

#endif
