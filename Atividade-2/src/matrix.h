/**
 * @file matrix.h
 * @brief Geração determinística de matrizes e utilitários de memória.
 *
 * Os elementos de A e B são função apenas de (semente, i, j) globais. Assim cada
 * processo gera diretamente os seus blocos, sem comunicação, e a verificação pode
 * regenerar as matrizes completas no processo 0 com exatamente os mesmos valores,
 * qualquer que seja a distribuição.
 */
#ifndef MATMUL_MATRIX_H
#define MATMUL_MATRIX_H

#include <stddef.h>
#include <stdint.h>

enum { SEED_A = 1, SEED_B = 2, SEED_X = 3 };

/** Valor do elemento (i, j) da matriz de semente @p seed, uniforme em [-1, 1). */
float matrix_value(uint64_t seed, int i, int j);

/**
 * Preenche o bloco linhas [row0, row0+rows) x colunas [col0, col0+cols) da matriz
 * de semente @p seed em @p M (row-major, leading dimension @p ld).
 */
void matrix_fill_block(float *M, int ld, uint64_t seed, int row0, int rows, int col0, int cols);

/** malloc alinhado a 64 bytes; aborta o programa se faltar memória. */
void *xmalloc(size_t bytes);

#endif
