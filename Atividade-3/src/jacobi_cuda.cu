/**
 * @file jacobi_cuda.cu
 * @brief Kernels CUDA do método de Jacobi 2D (ver jacobi_cuda.cuh).
 *
 * Convenção de índices: x -> coluna j (contígua na memória, acesso coalescido),
 * y -> linha i. Todas as variantes usam a mesma ordem de soma da versão sequencial.
 */
#include "jacobi_cuda.cuh"

#include <cstring>

CudaVariant cuda_variant_from_name(const char *name)
{
    if (!strcmp(name, "naive")) return CU_NAIVE;
    if (!strcmp(name, "shared")) return CU_SHARED;
    if (!strcmp(name, "shared_rt")) return CU_SHARED_RT;
    if (!strcmp(name, "fused2_rt")) return CU_FUSED2_RT;
    if (!strcmp(name, "coarse")) return CU_COARSE;
    if (!strcmp(name, "fused2")) return CU_FUSED2;
    if (!strcmp(name, "graph")) return CU_GRAPH;
    return CU_INVALID;
}

__device__ __forceinline__ real stencil(real up, real dn, real left, real right)
{
    return 0.25f * (((up + dn) + left) + right);
}

/* ------------------------------------------------------------------------------ */
/* naive: 1 thread por ponto interno                                               */
/* ------------------------------------------------------------------------------ */
__global__ void k_naive(const real *__restrict__ u, real *__restrict__ v, int n)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x + 1;
    const int i = blockIdx.y * blockDim.y + threadIdx.y + 1;
    if (i < n - 1 && j < n - 1) {
        const size_t c = (size_t)i * n + j;
        v[c] = stencil(u[c - n], u[c + n], u[c - 1], u[c + 1]);
    }
}

/* ------------------------------------------------------------------------------ */
/* shared: ladrilho com halo 1 na memória compartilhada                            */
/* ------------------------------------------------------------------------------ */
/* BX, BY > 0: dimensões do bloco fixas em tempo de compilação (laços de carga com
 * número de passos constante, desenrolados: as leituras da memória global são
 * emitidas juntas e as divisões por W viram multiplicações). BX = BY = 0: versão
 * genérica, com as dimensões lidas de blockDim (variante shared_rt). */
template <int BX, int BY>
__global__ void k_shared(const real *__restrict__ u, real *__restrict__ v, int n)
{
    extern __shared__ real s[];
    const int bx = BX ? BX : blockDim.x, by = BY ? BY : blockDim.y;
    const int W = bx + 2, area = (by + 2) * W, nt = bx * by;
    const int i0 = blockIdx.y * by + 1, j0 = blockIdx.x * bx + 1; /* 1o ponto do bloco */
    const int tid = threadIdx.y * bx + threadIdx.x;
    const int passes = (area + nt - 1) / nt;
#pragma unroll
    for (int k = 0; k < passes; k++) {
        const int idx = tid + k * nt;
        if (idx < area) {
            const int r = idx / W, c = idx - r * W;
            const int gi = i0 - 1 + r, gj = j0 - 1 + c;
            s[idx] = (gi < n && gj < n) ? u[(size_t)gi * n + gj] : 0.0f;
        }
    }
    __syncthreads();
    const int i = i0 + threadIdx.y, j = j0 + threadIdx.x;
    if (i < n - 1 && j < n - 1) {
        const real *p = s + (threadIdx.y + 1) * W + threadIdx.x + 1;
        v[(size_t)i * n + j] = stencil(p[-W], p[W], p[-1], p[1]);
    }
}

/* ------------------------------------------------------------------------------ */
/* coarse: cy pontos por thread ao longo da coluna, janela deslizante em registros */
/* ------------------------------------------------------------------------------ */
__global__ void k_coarse(const real *__restrict__ u, real *__restrict__ v, int n, int cy)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x + 1;
    const int ib = 1 + (blockIdx.y * blockDim.y + threadIdx.y) * cy;
    if (j >= n - 1 || ib >= n - 1) return;
    const int ie = min(ib + cy, n - 1);
    size_t c = (size_t)ib * n + j;
    real up = u[c - n], ce = u[c];
    for (int i = ib; i < ie; i++, c += n) {
        const real dn = u[c + n];
        v[c] = stencil(up, dn, u[c - 1], u[c + 1]);
        up = ce;
        ce = dn;
    }
}

/* ------------------------------------------------------------------------------ */
/* fused2: 2 iterações por kernel (bloqueio temporal na memória compartilhada)     */
/* ------------------------------------------------------------------------------ */
/* O bloco produz os pontos (i, j) com i em [gi0, gi0+by) e j em [gj0, gj0+bx)
 * (contando as bordas). Carrega u em [gi0-2, gi0+by+2) x [gj0-2, gj0+bx+2), calcula
 * a iteração intermediária t em [gi0-1, gi0+by+1) x [gj0-1, gj0+bx+1) e então v. Na
 * borda do domínio t = u (bordas constantes). BX, BY: como em k_shared. */
template <int BX, int BY>
__global__ void k_fused2(const real *__restrict__ u, real *__restrict__ v, int n)
{
    extern __shared__ real s[];
    const int bx = BX ? BX : blockDim.x, by = BY ? BY : blockDim.y;
    const int W4 = bx + 4, W2 = bx + 2, nt = bx * by;
    const int area4 = (by + 4) * W4, area2 = (by + 2) * W2;
    real *su = s;            /* (by+4) x (bx+4) */
    real *st = s + area4;    /* (by+2) x (bx+2) */
    const int gi0 = blockIdx.y * by, gj0 = blockIdx.x * bx;
    const int tid = threadIdx.y * bx + threadIdx.x;

    const int passes4 = (area4 + nt - 1) / nt;
#pragma unroll
    for (int k = 0; k < passes4; k++) {
        const int idx = tid + k * nt;
        if (idx < area4) {
            const int r = idx / W4, c = idx - r * W4;
            const int gi = gi0 - 2 + r, gj = gj0 - 2 + c;
            su[idx] = (gi >= 0 && gi < n && gj >= 0 && gj < n) ? u[(size_t)gi * n + gj]
                                                                : 0.0f;
        }
    }
    __syncthreads();
    const int passes2 = (area2 + nt - 1) / nt;
#pragma unroll
    for (int k = 0; k < passes2; k++) {
        const int idx = tid + k * nt;
        if (idx < area2) {
            const int r = idx / W2, c = idx - r * W2;
            const int gi = gi0 - 1 + r, gj = gj0 - 1 + c;
            const real *p = su + (r + 1) * W4 + (c + 1);
            st[idx] = (gi <= 0 || gi >= n - 1 || gj <= 0 || gj >= n - 1)
                          ? *p /* borda (ou fora do domínio, nunca usado) */
                          : stencil(p[-W4], p[W4], p[-1], p[1]);
        }
    }
    __syncthreads();
    const int i = gi0 + threadIdx.y, j = gj0 + threadIdx.x;
    if (i >= 1 && i < n - 1 && j >= 1 && j < n - 1) {
        const real *p = st + (threadIdx.y + 1) * W2 + threadIdx.x + 1;
        v[(size_t)i * n + j] = stencil(p[-W2], p[W2], p[-1], p[1]);
    }
}

/* Instâncias com bloco fixo em tempo de compilação (os blocos da varredura). */
typedef void (*StencilKernel)(const real *__restrict__, real *__restrict__, int);
struct TileInst {
    int bx, by;
    StencilKernel shared, fused2;
};
#define TILE(X, Y) {X, Y, k_shared<X, Y>, k_fused2<X, Y>}
static const TileInst kTiles[] = {
    TILE(32, 1),  TILE(32, 2),  TILE(32, 4), TILE(32, 8),  TILE(32, 16), TILE(32, 32),
    TILE(64, 2),  TILE(64, 4),  TILE(64, 8), TILE(128, 1), TILE(128, 2), TILE(128, 4),
    TILE(256, 1), TILE(256, 2), TILE(16, 8), TILE(16, 16), TILE(8, 8)};

/** Kernel para o bloco (bx, by): a instância fixa, se existir, ou a genérica. */
static StencilKernel pick_tile(int bx, int by, bool fused, bool generic)
{
    if (!generic)
        for (const TileInst &t : kTiles)
            if (t.bx == bx && t.by == by) return fused ? t.fused2 : t.shared;
    return fused ? k_fused2<0, 0> : k_shared<0, 0>;
}

/* ------------------------------------------------------------------------------ */
/* Execução                                                                        */
/* ------------------------------------------------------------------------------ */
static inline int cdiv(int a, int b) { return (a + b - 1) / b; }

/** Enfileira as iterações (usado diretamente e na captura do grafo). */
static real *enqueue(const CudaRunner *r, CudaVariant kind)
{
    const int n = r->n;
    const dim3 block(r->bx, r->by);
    const dim3 grid_in(cdiv(n - 2, r->bx), cdiv(n - 2, r->by));     /* pontos internos */
    real *cur = r->d_u, *nxt = r->d_v;
    int it = 0;
    if (kind == CU_FUSED2 || kind == CU_FUSED2_RT) {
        const dim3 grid_all(cdiv(n, r->bx), cdiv(n, r->by));         /* todos os pontos */
        const size_t shm = sizeof(real) * ((r->by + 4) * (r->bx + 4) + (r->by + 2) * (r->bx + 2));
        const StencilKernel k = pick_tile(r->bx, r->by, true, kind == CU_FUSED2_RT);
        for (; it + 1 < r->iters; it += 2) {
            k<<<grid_all, block, shm, r->stream>>>(cur, nxt, n);
            real *t = cur; cur = nxt; nxt = t;
        }
        /* número ímpar de iterações: a última é uma iteração simples */
    }
    const StencilKernel ks = pick_tile(r->bx, r->by, false, kind == CU_SHARED_RT);
    const size_t shm1 = sizeof(real) * (r->bx + 2) * (r->by + 2);
    for (; it < r->iters; it++) {
        switch (kind) {
        case CU_SHARED:
        case CU_SHARED_RT: ks<<<grid_in, block, shm1, r->stream>>>(cur, nxt, n); break;
        case CU_COARSE: {
            const dim3 grid_c(cdiv(n - 2, r->bx), cdiv(cdiv(n - 2, r->cy), r->by));
            k_coarse<<<grid_c, block, 0, r->stream>>>(cur, nxt, n, r->cy);
            break;
        }
        default: k_naive<<<grid_in, block, 0, r->stream>>>(cur, nxt, n);
        }
        real *t = cur; cur = nxt; nxt = t;
    }
    return cur;
}

void runner_init(CudaRunner *r, CudaVariant kind, const Options *o, real *d_u, real *d_v,
                 cudaStream_t stream)
{
    r->kind = kind;
    r->n = o->n;
    r->iters = o->iters;
    r->bx = o->bx;
    r->by = o->by;
    r->cy = o->cy;
    r->d_u = d_u;
    r->d_v = d_v;
    r->stream = stream;
    r->graph = nullptr;
    r->graph_build_s = 0.0;
    if (kind == CU_GRAPH) {
        const double t0 = wtime();
        cudaGraph_t g;
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        enqueue(r, CU_NAIVE);
        CUDA_CHECK(cudaStreamEndCapture(stream, &g));
        CUDA_CHECK(cudaGraphInstantiate(&r->graph, g, 0));
        CUDA_CHECK(cudaGraphDestroy(g));
        r->graph_build_s = wtime() - t0;
    }
}

real *runner_run(CudaRunner *r)
{
    if (r->kind == CU_GRAPH) {
        CUDA_CHECK(cudaGraphLaunch(r->graph, r->stream));
        return (r->iters % 2) ? r->d_v : r->d_u;
    }
    return enqueue(r, r->kind);
}

void runner_free(CudaRunner *r)
{
    if (r->graph) CUDA_CHECK(cudaGraphExecDestroy(r->graph));
    r->graph = nullptr;
}
