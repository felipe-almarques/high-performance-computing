/*
 * Reordenação Reverse Cuthill-McKee (RCM) no grafo de blocos.
 *
 * A partição 1D em faixas contíguas de linhas só tem halo pequeno se a matriz
 * tiver banda estreita. O RCM numera de novo as linhas de bloco (os nós do
 * grafo cujas arestas são os blocos b x b não nulos) para reduzir a banda; as
 * b linhas de cada bloco se movem juntas, então a estrutura de blocos (p.ex.
 * os 3 graus de liberdade de um nó de elementos finitos) é preservada.
 * O sistema resolvido é P A P^T (P x) = P b, equivalente ao original.
 */
#ifndef REORDER_H
#define REORDER_H

#include <stdint.h>

#include "matrix.h"

/* Calcula a permutação RCM das linhas de escalar: perm[novo] = antigo.
 * Se n não é múltiplo de b, o bloco incompleto continua por último. */
void rcm_block_perm(const Csr *A, int b, int *perm);

/* B = P A P^T, com perm[novo] = antigo (linhas ordenadas por coluna). */
void csr_permute(const Csr *A, const int *perm, Csr *B);

/* Largura de banda máxima em blocos: max |I - J| sobre os blocos não nulos. */
int64_t csr_block_bandwidth(const Csr *A, int b);

#endif
