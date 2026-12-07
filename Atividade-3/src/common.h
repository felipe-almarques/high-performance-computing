/**
 * @file common.h
 * @brief Partes comuns às versões sequencial, OpenMP e CUDA do método de Jacobi 2D:
 *        opções de linha de comando, malha, inicialização, versão sequencial de
 *        referência, cache da referência em disco, validação e saída CSV.
 *
 * Problema: malha N x N em float (inclui as bordas). Cada iteração substitui cada
 * ponto interno pela média dos quatro vizinhos,
 *     v[i][j] = 0.25 * (((u[i-1][j] + u[i+1][j]) + u[i][j-1]) + u[i][j+1]),
 * e as bordas ficam constantes. Todas as versões usam essa mesma ordem de soma.
 */
#ifndef JACOBI_COMMON_H
#define JACOBI_COMMON_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef float real;

/** Opções de execução (ver options_parse e o README). */
typedef struct {
    char version[16];   /**< seq | omp | copy (CPU); cuda | bw (GPU)           */
    char variant[16];   /**< variante da versão (p.ex. naive, region, fused2)   */
    int n;              /**< ordem da malha, incluindo as bordas                */
    int iters;          /**< número fixo de iterações                           */
    int reps;           /**< repetições medidas                                 */
    int warmup;         /**< repetições de aquecimento (não medidas)            */
    int threads;        /**< threads OpenMP (0: padrão do runtime)              */
    int bx, by;         /**< dimensões do bloco CUDA (x: colunas, y: linhas)    */
    int cy;             /**< linhas por thread (variante CUDA coarse)           */
    int pinned;         /**< 1: memória do host fixada (cudaMallocHost)         */
    int check;          /**< 1: valida contra a referência sequencial           */
    double rtol, atol;  /**< tolerâncias: |x - ref| <= atol + rtol * |ref|      */
    unsigned long seed; /**< semente dos dados iniciais                         */
    char ref_dir[512];  /**< diretório do cache da referência                   */
    char tag[32];       /**< rótulo do experimento (vai para a saída)           */
} Options;

/** Resultado da comparação elemento a elemento com a referência. */
typedef struct {
    double max_abs;     /**< maior erro absoluto                                */
    double max_rel;     /**< maior erro relativo |x - ref| / |ref|              */
    long nfail;         /**< elementos fora da tolerância                        */
    int ok;             /**< 1 se todos os elementos passaram                    */
} VerifyResult;

void options_parse(Options *o, int argc, char **argv, const char *prog);

real *grid_alloc(int n);
void grid_free(real *u);
/** Inicializa as linhas [i0, i1) da malha: bordas e interior com valores
 *  pseudoaleatórios em [0, 1) que dependem só de (semente, i, j). */
void grid_init_rows(real *u, int n, unsigned long seed, int i0, int i1);
void grid_init(real *u, int n, unsigned long seed);

double wtime(void);

/** Versão sequencial (referência). Executa `iters` iterações alternando u e v e
 *  devolve o ponteiro para a malha com o resultado final (u ou v). */
real *jacobi_seq(real *u, real *v, int n, int iters);

VerifyResult verify(const real *x, const real *ref, int n, double rtol, double atol);

/** Referência sequencial para (n, iters, seed): lê do cache em o->ref_dir ou, se
 *  não existir, calcula com jacobi_seq e grava. *t_ref recebe o tempo gasto e
 *  *source indica "cache" ou "calculada". Devolve um vetor alocado (grid_free). */
real *reference_get(const Options *o, double *t_ref, const char **source);
/** Grava u como referência de (n, iters, seed), se ainda não houver uma. */
void reference_save(const Options *o, const real *u);

/** Pontos atualizados por segundo (10^9) e banda efetiva mínima (8 B por ponto). */
double glups(int n, int iters, double t);

void print_info_common(const Options *o, const char *prog);
void print_header(void);
void print_result(const Options *o, int threads, const char *bind, int rep, double t,
                  double h2d, double d2h);
void print_verify(const Options *o, int threads, const char *bind, VerifyResult r,
                  double t_verify, double t_ref, const char *source);

#ifdef __cplusplus
}
#endif
#endif
