/**
 * @file main_cuda.cu
 * @brief Driver da versão CUDA (-v cuda -k VARIANTE) e do teste de banda da GPU
 *        (-v bw: cudaMemcpy dispositivo -> dispositivo).
 *
 * Cada repetição: inicializa a malha no host (fora do tempo), copia para a GPU (H2D),
 * executa as `iters` iterações e copia o resultado de volta (D2H). Os três trechos são
 * medidos com eventos CUDA no mesmo stream: time_s é só o das iterações; h2d_s e d2h_s
 * são as transferências. A validação compara o resultado da última repetição, ponto a
 * ponto, com a referência sequencial (tempo medido à parte).
 */
#include "jacobi_cuda.cuh"

#include <cstring>

static void print_device_info(void)
{
    int dev, drv, rt, mem_clock, bus_width, sm_clock;
    cudaDeviceProp p;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaGetDeviceProperties(&p, dev));
    CUDA_CHECK(cudaDriverGetVersion(&drv));
    CUDA_CHECK(cudaRuntimeGetVersion(&rt));
    CUDA_CHECK(cudaDeviceGetAttribute(&mem_clock, cudaDevAttrMemoryClockRate, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&bus_width, cudaDevAttrGlobalMemoryBusWidth, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&sm_clock, cudaDevAttrClockRate, dev));
    size_t free_b, total_b;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    const char *vis = getenv("CUDA_VISIBLE_DEVICES");
    printf("INFO,gpu=%s,cc=%d.%d,sms=%d,mem_total_gib=%.2f,l2_mib=%.1f,smem_per_block_kib=%zu,"
           "sm_clock_mhz=%d,mem_clock_mhz=%d,bus_bits=%d,driver=%d,runtime=%d,visible=%s\n",
           p.name, p.major, p.minor, p.multiProcessorCount, total_b / 1073741824.0,
           p.l2CacheSize / 1048576.0, p.sharedMemPerBlock / 1024, sm_clock / 1000,
           mem_clock / 1000, bus_width, drv, rt, vis ? vis : "-");
}

static real *host_alloc(size_t bytes, int pinned)
{
    void *p = nullptr;
    if (pinned) CUDA_CHECK(cudaMallocHost(&p, bytes));
    else p = malloc(bytes);
    if (!p) {
        fprintf(stderr, "ERRO: sem memória no host\n");
        exit(1);
    }
    return (real *)p;
}

static void host_free(real *p, int pinned)
{
    if (pinned) CUDA_CHECK(cudaFreeHost(p));
    else free(p);
}

static float elapsed_s(cudaEvent_t a, cudaEvent_t b)
{
    float ms;
    CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
    return ms * 1e-3f;
}

int main(int argc, char **argv)
{
    Options o;
    options_parse(&o, argc, argv, "jacobi_cuda");
    const int is_bw = !strcmp(o.version, "bw");
    CudaVariant kind = CU_NAIVE;
    if (!is_bw && (strcmp(o.version, "cuda") ||
                   (kind = cuda_variant_from_name(o.variant)) == CU_INVALID)) {
        fprintf(stderr, "ERRO: use -v cuda -k VARIANTE (ver -h) ou -v bw\n");
        return 2;
    }
    const int n = o.n;
    const size_t bytes = sizeof(real) * (size_t)n * n;

    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaFree(0)); /* cria o contexto fora das medições */
    print_info_common(&o, "jacobi_cuda");
    print_device_info();
    print_header();

    cudaStream_t stream;
    cudaEvent_t ev[4];
    CUDA_CHECK(cudaStreamCreate(&stream));
    for (auto &e : ev) CUDA_CHECK(cudaEventCreate(&e));
    real *d_u, *d_v;
    CUDA_CHECK(cudaMalloc(&d_u, bytes));
    CUDA_CHECK(cudaMalloc(&d_v, bytes));

    if (is_bw) {
        /* Banda de cópia na GPU: lê e escreve N^2 elementos por iteração (8 B/elemento) */
        CUDA_CHECK(cudaMemset(d_u, 0, bytes));
        CUDA_CHECK(cudaMemset(d_v, 0, bytes));
        for (int rep = -o.warmup; rep < o.reps; rep++) {
            CUDA_CHECK(cudaEventRecord(ev[0], stream));
            for (int it = 0; it < o.iters; it++)
                CUDA_CHECK(cudaMemcpyAsync(it % 2 ? d_u : d_v, it % 2 ? d_v : d_u, bytes,
                                           cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaEventRecord(ev[1], stream));
            CUDA_CHECK(cudaEventSynchronize(ev[1]));
            const double t = elapsed_s(ev[0], ev[1]);
            if (rep >= 0) {
                const double g = (double)n * n * o.iters / t * 1e-9;
                printf("RESULT,%s,bw,memcpy,%d,%d,0,-,0,0,0,0,%d,%.6f,%.4f,%.3f,0,0\n", o.tag, n,
                       o.iters, rep, t, g, 8.0 * g);
            }
        }
        CUDA_CHECK(cudaFree(d_u));
        CUDA_CHECK(cudaFree(d_v));
        return 0;
    }

    real *h_u = host_alloc(bytes, o.pinned), *h_res = host_alloc(bytes, o.pinned);
    CudaRunner runner;
    runner_init(&runner, kind, &o, d_u, d_v, stream);
    if (kind == CU_GRAPH) printf("INFO,graph_build_s=%.4f\n", runner.graph_build_s);

    for (int rep = -o.warmup; rep < o.reps; rep++) {
        grid_init(h_u, n, o.seed);
        CUDA_CHECK(cudaEventRecord(ev[0], stream));
        CUDA_CHECK(cudaMemcpyAsync(d_u, h_u, bytes, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_v, h_u, bytes, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaEventRecord(ev[1], stream));
        real *d_res = runner_run(&runner);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(ev[2], stream));
        CUDA_CHECK(cudaMemcpyAsync(h_res, d_res, bytes, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaEventRecord(ev[3], stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (rep >= 0)
            print_result(&o, 1, "-", rep, elapsed_s(ev[1], ev[2]), elapsed_s(ev[0], ev[1]),
                         elapsed_s(ev[2], ev[3]));
    }

    int status = 0;
    if (o.check) {
        double t_ref;
        const char *source;
        real *ref = reference_get(&o, &t_ref, &source);
        const double t0 = wtime();
        VerifyResult r = verify(h_res, ref, n, o.rtol, o.atol);
        print_verify(&o, 1, "-", r, wtime() - t0, t_ref, source);
        grid_free(ref);
        status = r.ok ? 0 : 3;
    }

    runner_free(&runner);
    host_free(h_u, o.pinned);
    host_free(h_res, o.pinned);
    CUDA_CHECK(cudaFree(d_u));
    CUDA_CHECK(cudaFree(d_v));
    for (auto &e : ev) CUDA_CHECK(cudaEventDestroy(e));
    CUDA_CHECK(cudaStreamDestroy(stream));
    return status;
}
