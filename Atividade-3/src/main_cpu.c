/**
 * @file main_cpu.c
 * @brief Driver das versões de CPU: sequencial (-v seq), OpenMP (-v omp -k VARIANTE)
 *        e teste de banda de memória (-v copy).
 *
 * Para cada repetição (precedida de `warmup` repetições não medidas): inicializa a
 * malha (fora do tempo), executa `iters` iterações e mede só esse laço. Ao final,
 * compara o resultado da última repetição com a referência sequencial (tempo medido
 * à parte). A versão sequencial grava o seu resultado no cache da referência.
 */
#include "common.h"
#include "jacobi_omp.h"

#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv)
{
    Options o;
    options_parse(&o, argc, argv, "jacobi_cpu");
    const int is_seq = !strcmp(o.version, "seq");
    const int is_omp = !strcmp(o.version, "omp");
    const int is_copy = !strcmp(o.version, "copy");
    OmpVariant k = OMP_REGION;
    if (is_omp && (k = omp_variant_from_name(o.variant)) == OMP_INVALID) {
        fprintf(stderr, "ERRO: variante OpenMP desconhecida: %s\n", o.variant);
        return 2;
    }
    if (!is_seq && !is_omp && !is_copy) {
        fprintf(stderr, "ERRO: versão desconhecida para jacobi_cpu: %s\n", o.version);
        return 2;
    }
    if (o.threads > 0) omp_set_num_threads(o.threads);
    const int threads = is_seq ? 1 : omp_get_max_threads();
    const char *bind = getenv("OMP_PROC_BIND") ? getenv("OMP_PROC_BIND") : "-";
    const char *places = getenv("OMP_PLACES") ? getenv("OMP_PLACES") : "-";

    print_info_common(&o, "jacobi_cpu");
    printf("INFO,threads=%d,omp_proc_bind=%s,omp_places=%s,openmp=%d\n", threads, bind,
           places, _OPENMP);
    print_header();

    const int n = o.n;
    real *u = grid_alloc(n), *v = grid_alloc(n), *res = NULL;

    if (is_copy) {
        /* Banda de cópia: N^2 elementos lidos e escritos por iteração (8 B/elemento) */
        for (int rep = -o.warmup; rep < o.reps; rep++) {
            const double t = copy_bandwidth(u, v, (size_t)n * n, o.iters);
            if (rep >= 0) {
                const double g = (double)n * n * o.iters / t * 1e-9;
                printf("RESULT,%s,copy,-,%d,%d,%d,%s,0,0,0,0,%d,%.6f,%.4f,%.3f,0,0\n", o.tag,
                       n, o.iters, threads, bind, rep, t, g, 8.0 * g);
            }
        }
        grid_free(u);
        grid_free(v);
        return 0;
    }

    for (int rep = -o.warmup; rep < o.reps; rep++) {
        if (is_seq) {
            grid_init(u, n, o.seed);
            grid_init(v, n, o.seed);
        } else {
            omp_init(k, u, v, n, o.seed);
        }
        const double t0 = wtime();
        res = is_seq ? jacobi_seq(u, v, n, o.iters) : jacobi_omp(k, u, v, n, o.iters);
        const double t = wtime() - t0;
        if (rep >= 0) print_result(&o, threads, bind, rep, t, 0.0, 0.0);
    }
    if (is_seq) reference_save(&o, res);

    int status = 0;
    if (o.check) {
        double t_ref;
        const char *source;
        real *ref = reference_get(&o, &t_ref, &source);
        const double t0 = wtime();
        VerifyResult r = verify(res, ref, n, o.rtol, o.atol);
        print_verify(&o, threads, bind, r, wtime() - t0, t_ref, source);
        grid_free(ref);
        status = r.ok ? 0 : 3;
    }
    grid_free(u);
    grid_free(v);
    return status;
}
