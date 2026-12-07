/**
 * @file verify.h
 * @brief Verificação de corretude do produto distribuído.
 *
 * O bloco C de cada processo é reunido no processo 0, que regenera A e B
 * (geração determinística) e compara o resultado com uma referência:
 *  - full:      C_ref = A * B calculada em precisão dupla (cblas_dgemm);
 *               erro = ||C - C_ref||_F / ||C_ref||_F  e  max |C - C_ref|.
 *  - freivalds: para um vetor aleatório x, compara C*x com A*(B*x), ambos em
 *               double (custo O(N^2)); erro = ||C x - A(B x)||_2 / ||A(B x)||_2.
 * A verificação passa se erro <= tol. O padrão tol = N * u, com u = 2^-24 a
 * unidade de arredondamento de float, segue o limite clássico gamma_N ~ N*u do
 * erro de um produto interno de N termos em precisão simples.
 */
#ifndef MATMUL_VERIFY_H
#define MATMUL_VERIFY_H

#include "grid.h"
#include "options.h"

typedef struct {
    double err_rel;  /**< erro relativo (norma de Frobenius ou norma-2 de Freivalds) */
    double err_max;  /**< maior erro absoluto por elemento (apenas no modo full)       */
    double tol;      /**< tolerância usada                                             */
    int pass;        /**< 1 se err_rel <= tol                                          */
    double seconds;  /**< tempo total da verificação (reunião + referência + comparação) */
} VerifyResult;

/** Executa a verificação (coletiva). O resultado é válido em todos os processos. */
void verify_product(const Grid *g, const Options *opt, const float *C_local, VerifyResult *res);

#endif
