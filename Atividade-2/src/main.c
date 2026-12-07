/**
 * @file main.c
 * @brief Multiplicação de matrizes em blocos: serial, MPI (SUMMA) e MPI + OpenBLAS.
 *
 * Fluxo:
 *   1. lê as opções e monta a grade de processos;
 *   2. cada processo gera os seus blocos de A e B (geração determinística);
 *   3. executa `warmup` multiplicações não medidas e `reps` medidas. O tempo de
 *      uma repetição vai do MPI_Barrier inicial até o fim da multiplicação no
 *      processo mais lento (máximo entre os processos). Inclui comunicação e
 *      cálculo; não inclui alocação, geração das matrizes nem verificação;
 *   4. verifica a corretude (tempo medido e reportado separadamente).
 *
 * Saída (stdout do processo 0), uma linha CSV por evento:
 *   INFO,...    configuração efetiva da execução
 *   RESULT,...  uma linha por repetição medida
 *   VERIFY,...  resultado da verificação de corretude
 */
#define _GNU_SOURCE
#include "grid.h"
#include "kernels.h"
#include "matrix.h"
#include "options.h"
#include "summa.h"
#include "verify.h"

#include <cblas.h>
#include <mpi.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Declarados pelo OpenBLAS (cblas.h); repetidos aqui por clareza. */
void openblas_set_num_threads(int num_threads);
int openblas_get_num_threads(void);
char *openblas_get_config(void);

/** Núcleos no conjunto de afinidade deste processo (binding feito pelo mpiexec). */
static int cores_in_affinity(void)
{
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof set, &set) != 0) return -1;
    return CPU_COUNT(&set);
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int world_rank, world_size;
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    Options opt;
    if (options_parse(argc, argv, &opt, world_rank == 0)) {
        MPI_Finalize();
        return 1;
    }
    if (opt.version == VERSION_SERIAL && world_size != 1) {
        if (world_rank == 0) fprintf(stderr, "ERRO: a versão serial usa exatamente 1 processo\n");
        MPI_Finalize();
        return 1;
    }

    Grid g;
    if (grid_create(&g, opt.grid_rows, opt.grid_cols)) {
        if (world_rank == 0) fprintf(stderr, "ERRO: grade %dx%d incompatível com %d processos\n",
                                     opt.grid_rows, opt.grid_cols, world_size);
        MPI_Finalize();
        return 1;
    }
    if (opt.n < g.pr || opt.n < g.pc) {
        if (g.rank == 0) fprintf(stderr, "ERRO: N=%d menor que a grade %dx%d\n", opt.n, g.pr, g.pc);
        MPI_Finalize();
        return 1;
    }

    /* Número de threads do OpenBLAS definido explicitamente (só a versão blas o usa). */
    openblas_set_num_threads(opt.threads);
    const int blas_threads = openblas_get_num_threads();
    int cores = cores_in_affinity(), cores_min, cores_max;
    MPI_Allreduce(&cores, &cores_min, 1, MPI_INT, MPI_MIN, g.comm);
    MPI_Allreduce(&cores, &cores_max, 1, MPI_INT, MPI_MAX, g.comm);

    /* ---- Blocos locais e geração das matrizes (fora da medição) ---------------- */
    const int n = opt.n;
    const int m_loc = part_size(n, g.pr, g.myrow), n_loc = part_size(n, g.pc, g.mycol);
    const int row0 = part_start(n, g.pr, g.myrow), col0 = part_start(n, g.pc, g.mycol);
    /* A: linhas da faixa myrow x colunas da faixa mycol; B: idem (ver grid.h) */
    float *A = xmalloc(sizeof(float) * (size_t)m_loc * n_loc);
    float *B = xmalloc(sizeof(float) * (size_t)m_loc * n_loc);
    float *C = xmalloc(sizeof(float) * (size_t)m_loc * n_loc);

    MPI_Barrier(g.comm);
    double t_gen = MPI_Wtime();
    matrix_fill_block(A, n_loc, SEED_A, row0, m_loc, col0, n_loc);
    matrix_fill_block(B, n_loc, SEED_B, row0, m_loc, col0, n_loc);
    t_gen = MPI_Wtime() - t_gen;
    double t_gen_max;
    MPI_Reduce(&t_gen, &t_gen_max, 1, MPI_DOUBLE, MPI_MAX, 0, g.comm);

    SummaWork work = {0};
    if (opt.version != VERSION_SERIAL) summa_work_alloc(&work, &g, n, opt.block);
    const KernelKind kernel = opt.version == VERSION_MPI_BLAS ? KERNEL_BLAS : KERNEL_BLOCKED;

    if (g.rank == 0) {
        printf("INFO,tag=%s,version=%s,n=%d,block=%d,procs=%d,grid=%dx%d,nodes=%d,ppn=%d,"
               "blas_threads=%d,cores_per_proc=%d-%d,reps=%d,warmup=%d,verify=%s,gen_s=%.4f,"
               "openblas=%s\n",
               opt.tag, version_name(opt.version), n, opt.block, g.size, g.pr, g.pc, g.nodes,
               g.ppn_max, blas_threads, cores_min, cores_max, opt.reps, opt.warmup,
               verify_name(opt.verify), t_gen_max, openblas_get_config());
        printf("HEADER,tag,version,n,block,procs,pr,pc,nodes,ppn,threads,rep,time_s,gflops,"
               "comp_max_s,comm_max_s,comp_avg_s,comm_avg_s\n");
        fflush(stdout);
    }

    /* ---- Multiplicações: aquecimento (rep < 0) + repetições medidas ------------ */
    const double flops = 2.0 * (double)n * n * n;
    for (int rep = -opt.warmup; rep < opt.reps; rep++) {
        memset(C, 0, sizeof(float) * (size_t)m_loc * n_loc);
        SummaTimes st = {0.0, 0.0};

        MPI_Barrier(g.comm);
        const double t0 = MPI_Wtime();
        if (opt.version == VERSION_SERIAL) {
            gemm_blocked(n, n, n, A, n, B, n, C, n, opt.block);
            st.comp = MPI_Wtime() - t0;
        } else {
            summa_multiply(&g, n, opt.block, kernel, A, B, C, &work, &st);
        }
        const double elapsed = MPI_Wtime() - t0;

        /* [0]=tempo, [1]=cálculo, [2]=comunicação: máximo e soma entre processos */
        double local[3] = {elapsed, st.comp, st.comm}, vmax[3], vsum[3];
        MPI_Reduce(local, vmax, 3, MPI_DOUBLE, MPI_MAX, 0, g.comm);
        MPI_Reduce(local, vsum, 3, MPI_DOUBLE, MPI_SUM, 0, g.comm);
        if (g.rank == 0 && rep >= 0) {
            printf("RESULT,%s,%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%.6f,%.3f,%.6f,%.6f,%.6f,%.6f\n",
                   opt.tag, version_name(opt.version), n, opt.block, g.size, g.pr, g.pc,
                   g.nodes, g.ppn_max, blas_threads, rep, vmax[0], flops / vmax[0] * 1e-9,
                   vmax[1], vmax[2], vsum[1] / g.size, vsum[2] / g.size);
            fflush(stdout);
        }
    }

    /* ---- Verificação de corretude (tempo separado) -------------------------------- */
    int status = 0;
    if (opt.verify != VERIFY_NONE) {
        VerifyResult vr;
        verify_product(&g, &opt, C, &vr);
        if (g.rank == 0)
            printf("VERIFY,%s,%s,%d,%d,%d,%s,%.3e,%.3e,%.3e,%s,%.3f\n", opt.tag,
                   version_name(opt.version), n, opt.block, g.size, verify_name(opt.verify),
                   vr.err_rel, vr.err_max, vr.tol, vr.pass ? "OK" : "FALHOU", vr.seconds);
        status = vr.pass ? 0 : 3;
    }

    if (opt.version != VERSION_SERIAL) summa_work_free(&work);
    free(A); free(B); free(C);
    grid_free(&g);
    MPI_Finalize();
    return status;
}
