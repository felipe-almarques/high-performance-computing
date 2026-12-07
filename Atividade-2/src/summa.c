/**
 * @file summa.c
 * @brief Algoritmo SUMMA sobre a grade 2D de processos.
 */
#include "summa.h"

#include "kernels.h"
#include "matrix.h"

#include <stdlib.h>
#include <string.h>

static inline int imin(int a, int b) { return a < b ? a : b; }

void summa_work_alloc(SummaWork *w, const Grid *g, int n, int b)
{
    const int m_loc = part_size(n, g->pr, g->myrow);
    const int n_loc = part_size(n, g->pc, g->mycol);
    w->a_panel = xmalloc(sizeof(float) * (size_t)m_loc * b);
    w->b_panel = xmalloc(sizeof(float) * (size_t)b * n_loc);
}

void summa_work_free(SummaWork *w)
{
    free(w->a_panel);
    free(w->b_panel);
}

void summa_multiply(const Grid *g, int n, int b, KernelKind kernel, const float *A_local,
                    const float *B_local, float *C_local, SummaWork *w, SummaTimes *t)
{
    const int m_loc = part_size(n, g->pr, g->myrow);   /* linhas de A e C locais   */
    const int n_loc = part_size(n, g->pc, g->mycol);   /* colunas de B e C locais  */
    const int ka_loc = part_size(n, g->pc, g->mycol);  /* colunas de A locais      */
    const int ka0 = part_start(n, g->pc, g->mycol);    /* 1a coluna global de A    */
    const int kb0 = part_start(n, g->pr, g->myrow);    /* 1a linha global de B     */

    for (int k = 0; k < n;) {
        /* donos do índice k: coluna da grade (para A) e linha da grade (para B) */
        const int owner_col = part_owner(n, g->pc, k);
        const int owner_row = part_owner(n, g->pr, k);
        int kb = imin(b, n - k);
        kb = imin(kb, part_start(n, g->pc, owner_col) + part_size(n, g->pc, owner_col) - k);
        kb = imin(kb, part_start(n, g->pr, owner_row) + part_size(n, g->pr, owner_row) - k);

        double t0 = MPI_Wtime();

        /* Painel de A: m_loc x kb, contíguo (lda = kb). O dono copia as colunas. */
        if (g->mycol == owner_col) {
            const float *src = A_local + (k - ka0);
            for (int i = 0; i < m_loc; i++)
                memcpy(w->a_panel + (size_t)i * kb, src + (size_t)i * ka_loc,
                       sizeof(float) * kb);
        }
        MPI_Bcast(w->a_panel, m_loc * kb, MPI_FLOAT, owner_col, g->row_comm);

        /* Painel de B: kb linhas contíguas de B_local; o dono envia direto do bloco. */
        float *b_panel = (g->myrow == owner_row)
                             ? (float *)B_local + (size_t)(k - kb0) * n_loc
                             : w->b_panel;
        MPI_Bcast(b_panel, kb * n_loc, MPI_FLOAT, owner_row, g->col_comm);

        double t1 = MPI_Wtime();
        if (kernel == KERNEL_BLAS)
            gemm_blas(m_loc, n_loc, kb, w->a_panel, kb, b_panel, n_loc, C_local, n_loc);
        else
            gemm_blocked(m_loc, n_loc, kb, w->a_panel, kb, b_panel, n_loc, C_local, n_loc, b);
        double t2 = MPI_Wtime();

        t->comm += t1 - t0;
        t->comp += t2 - t1;
        k += kb;
    }
}
