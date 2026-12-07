/**
 * @file jacobi_omp.h
 * @brief Variantes OpenMP do método de Jacobi 2D. Cada uma acrescenta uma
 *        otimização à anterior:
 *
 *  - naive:      `omp parallel for` em cada iteração (cria/sincroniza a equipe de
 *                threads a cada iteração); malha inicializada por uma só thread,
 *                logo todas as páginas ficam no nó NUMA dessa thread.
 *  - firsttouch: igual à naive, mas a inicialização é paralela com a mesma
 *                distribuição de linhas do cálculo (política "first touch": cada
 *                página fica no nó NUMA da thread que a usa).
 *  - region:     first touch + uma única região paralela em volta do laço de
 *                iterações (`omp for` com a barreira implícita entre iterações),
 *                laço interno com `omp simd`.
 */
#ifndef JACOBI_OMP_H
#define JACOBI_OMP_H

#include "common.h"

typedef enum { OMP_NAIVE, OMP_FIRSTTOUCH, OMP_REGION, OMP_INVALID } OmpVariant;

OmpVariant omp_variant_from_name(const char *name);

/** Inicializa u e v: paralela (first touch) em firsttouch/region, serial em naive. */
void omp_init(OmpVariant k, real *u, real *v, int n, unsigned long seed);

/** Executa `iters` iterações; devolve o ponteiro com o resultado (u ou v). */
real *jacobi_omp(OmpVariant k, real *u, real *v, int n, int iters);

/** Teste de banda: copia a -> b e b -> a, `iters` vezes no total (first touch). */
double copy_bandwidth(real *a, real *b, size_t len, int iters);

#endif
