/**
 * @file jacobi_cuda.cuh
 * @brief Variantes CUDA do método de Jacobi 2D. As malhas ficam na GPU durante
 *        todas as iterações (uma cópia para a GPU no início e uma de volta no fim).
 *
 *  - naive:  1 thread por ponto, leitura direta da memória global; 1 kernel por
 *            iteração, trocando os ponteiros entre iterações.
 *  - shared: o bloco carrega um ladrilho (by+2) x (bx+2) com halo na memória
 *            compartilhada e calcula a partir dela. Dimensões do bloco fixas em
 *            tempo de compilação (templates) para os blocos usuais; shared_rt usa
 *            a versão genérica, com as dimensões lidas em tempo de execução.
 *  - coarse: cada thread calcula `cy` pontos consecutivos de uma coluna, mantendo
 *            os vizinhos de cima, do centro e de baixo em registradores (1 leitura
 *            vertical por ponto em vez de 3).
 *  - fused2: bloqueio temporal - cada kernel avança 2 iterações: carrega um ladrilho
 *            com halo 2 na memória compartilhada, calcula a iteração intermediária
 *            (com halo 1) e depois a final. Metade dos acessos à memória global.
 *            fused2_rt: versão genérica (dimensões em tempo de execução).
 *  - graph:  kernel naive, mas as `iters` chamadas são capturadas num CUDA Graph e
 *            lançadas de uma vez (reduz o custo de lançamento por iteração).
 */
#ifndef JACOBI_CUDA_CUH
#define JACOBI_CUDA_CUH

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#include "common.h"

#define CUDA_CHECK(call)                                                                 \
    do {                                                                                 \
        cudaError_t err_ = (call);                                                       \
        if (err_ != cudaSuccess) {                                                       \
            fprintf(stderr, "ERRO CUDA %s:%d: %s\n", __FILE__, __LINE__,                 \
                    cudaGetErrorString(err_));                                           \
            exit(1);                                                                     \
        }                                                                                \
    } while (0)

enum CudaVariant {
    CU_NAIVE, CU_SHARED, CU_SHARED_RT, CU_COARSE, CU_FUSED2, CU_FUSED2_RT, CU_GRAPH,
    CU_INVALID
};

CudaVariant cuda_variant_from_name(const char *name);

/** Plano de execução de uma variante (o grafo é montado uma vez e reutilizado). */
struct CudaRunner {
    CudaVariant kind;
    int n, iters, bx, by, cy;
    real *d_u, *d_v;          /**< malhas na GPU                                  */
    cudaStream_t stream;
    cudaGraphExec_t graph;    /**< só na variante graph                           */
    double graph_build_s;     /**< tempo de captura + instanciação do grafo       */
};

void runner_init(CudaRunner *r, CudaVariant kind, const Options *o, real *d_u, real *d_v,
                 cudaStream_t stream);
/** Enfileira as `iters` iterações no stream; devolve o ponteiro com o resultado. */
real *runner_run(CudaRunner *r);
void runner_free(CudaRunner *r);

#endif
