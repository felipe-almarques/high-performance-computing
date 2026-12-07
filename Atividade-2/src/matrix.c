/**
 * @file matrix.c
 * @brief Geração determinística de matrizes e utilitários de memória.
 */
#include "matrix.h"

#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

/* Função de espalhamento splitmix64: bits bem distribuídos a partir de (seed, i, j). */
static inline uint64_t splitmix64(uint64_t x)
{
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

float matrix_value(uint64_t seed, int i, int j)
{
    /* chave única para i, j < 2^28 e seed < 2^8 */
    uint64_t h = splitmix64((seed << 56) ^ ((uint64_t)(uint32_t)i << 28) ^ (uint64_t)(uint32_t)j);
    /* 24 bits -> múltiplo de 2^-23 em [-1, 1): exatamente representável em float */
    return (float)((double)(h >> 40) * 0x1p-23 - 1.0);
}

void matrix_fill_block(float *M, int ld, uint64_t seed, int row0, int rows, int col0, int cols)
{
    for (int i = 0; i < rows; i++)
        for (int j = 0; j < cols; j++)
            M[(size_t)i * ld + j] = matrix_value(seed, row0 + i, col0 + j);
}

void *xmalloc(size_t bytes)
{
    void *p = NULL;
    if (bytes == 0) bytes = 64;
    if (posix_memalign(&p, 64, bytes) != 0) {
        fprintf(stderr, "ERRO: falha ao alocar %zu bytes\n", bytes);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    return p;
}
