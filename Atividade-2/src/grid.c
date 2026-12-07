/**
 * @file grid.c
 * @brief Grade 2D de processos.
 */
#include "grid.h"

#include <stdlib.h>
#include <string.h>

int grid_create(Grid *g, int pr, int pc)
{
    MPI_Comm_size(MPI_COMM_WORLD, &g->size);
    int dims[2] = {pr, pc};
    if (pr == 0 || pc == 0) {
        dims[0] = dims[1] = 0;
        MPI_Dims_create(g->size, 2, dims);
    }
    if (dims[0] * dims[1] != g->size) return 1;

    int periods[2] = {0, 0}, coords[2];
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, /*reorder=*/0, &g->comm);
    MPI_Comm_rank(g->comm, &g->rank);
    MPI_Cart_coords(g->comm, g->rank, 2, coords);
    g->pr = dims[0];
    g->pc = dims[1];
    g->myrow = coords[0];
    g->mycol = coords[1];

    int keep_cols[2] = {0, 1}, keep_rows[2] = {1, 0};
    MPI_Cart_sub(g->comm, keep_cols, &g->row_comm); /* varia a coluna: mesma linha */
    MPI_Cart_sub(g->comm, keep_rows, &g->col_comm); /* varia a linha: mesma coluna */

    /* Número de nós e processos por nó (só para registro na saída): conta os nomes
     * de host distintos. Não usamos MPI_COMM_TYPE_SHARED porque, no MPICH 5.0.2
     * instalado, ele devolve um comunicador por processo mesmo dentro de um nó. */
    char name[MPI_MAX_PROCESSOR_NAME] = {0};
    int len;
    MPI_Get_processor_name(name, &len);
    char *all = malloc((size_t)g->size * MPI_MAX_PROCESSOR_NAME);
    if (!all) return 1;
    MPI_Allgather(name, MPI_MAX_PROCESSOR_NAME, MPI_CHAR, all, MPI_MAX_PROCESSOR_NAME,
                  MPI_CHAR, MPI_COMM_WORLD);
    g->nodes = g->ppn_max = 0;
    for (int i = 0; i < g->size; i++) {
        const char *ni = all + (size_t)i * MPI_MAX_PROCESSOR_NAME;
        int first = 1, count = 0;
        for (int j = 0; j < g->size; j++) {
            if (strcmp(ni, all + (size_t)j * MPI_MAX_PROCESSOR_NAME) == 0) {
                count++;
                if (j < i) first = 0;
            }
        }
        g->nodes += first;
        if (count > g->ppn_max) g->ppn_max = count;
    }
    free(all);
    return 0;
}

void grid_free(Grid *g)
{
    MPI_Comm_free(&g->row_comm);
    MPI_Comm_free(&g->col_comm);
    MPI_Comm_free(&g->comm);
}
