/*
 * Block ELLPACK (BELL): a matriz é dividida em blocos b x b; cada linha de
 * blocos guarda o mesmo número w de posições (largura ELL), cada uma com o
 * índice da coluna de blocos e os b*b valores do bloco, densos e em ordem de
 * linhas. Linhas de blocos com menos de w blocos são completadas com blocos
 * de zeros (preenchimento ELL); dentro de cada bloco, as posições sem entrada
 * na matriz também são zeros (preenchimento do bloco).
 *
 * Layout: a linha de blocos i ocupa as posições [i*w, (i+1)*w) de col e os
 * valores [i*w*b*b, (i+1)*w*b*b) de val; len[i] é o número de blocos reais
 * (os primeiros da linha). Posições de preenchimento apontam para a coluna 0.
 */
#ifndef BELL_H
#define BELL_H

#include <stdint.h>

#include "options.h"

typedef struct {
    int nbr;        /* linhas de blocos */
    int b;          /* tamanho do bloco */
    int w;          /* largura ELL (posições por linha de blocos) */
    int *len;       /* blocos reais em cada linha de blocos */
    int *col;       /* nbr * w índices de coluna de blocos */
    double *val;    /* nbr * w * b * b valores */
    int64_t nblocks;/* soma de len */
} Bell;

/*
 * y = A1 x1 [+ A2 x2] (+ y, se accumulate), por linha de blocos, com OpenMP.
 * A2 pode ser NULL. Com full = 1, percorre as w posições de cada linha,
 * inclusive o preenchimento; com full = 0, só as len[i] posições reais.
 * Se dotv != NULL, devolve o produto interno local <dotv, y> (fusão do
 * produto interno do CG com o SpMV).
 */
typedef double (*BellKernel)(const Bell *A1, const double *x1, const Bell *A2,
                             const double *x2, double *y, int accumulate, int full,
                             const double *dotv);

/* Kernel para o tamanho de bloco b: com mode = KER_FIXED, uma versão com b
 * fixo em compilação (laços internos desenrolados) quando existir. */
BellKernel bell_kernel(int b, KernelMode mode);

void bell_free(Bell *A);

#endif
