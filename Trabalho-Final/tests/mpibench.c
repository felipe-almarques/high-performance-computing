/*
 * Microbenchmark MPI usado para diagnosticar a comunicação dentro do nó:
 * troca de vizinhos (como o halo: Irecv/Isend/Waitall com rank-1 e rank+1)
 * para vários tamanhos de mensagem e latência do MPI_Allreduce de 2 doubles.
 *   mpiexec -n 48 ./mpibench
 */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int rank, P;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);
    const int left = (rank + P - 1) % P, right = (rank + 1) % P;
    const size_t maxb = 1 << 20;
    char *sb = malloc(2 * maxb), *rb = malloc(2 * maxb);
    memset(sb, 1, 2 * maxb);
    memset(rb, 0, 2 * maxb);
    if (rank == 0) printf("BENCH,kind,bytes,us_per_op,MBps_per_rank\n");
    for (size_t bytes = 1024; bytes <= maxb; bytes *= 4) {
        const int reps = bytes >= (256 << 10) ? 50 : 300;
        MPI_Request rq[4];
        for (int it = -10; it < reps; it++) {
            if (it == 0) {
                MPI_Barrier(MPI_COMM_WORLD);
            }
            static double t0;
            if (it == 0) t0 = MPI_Wtime();
            MPI_Irecv(rb, (int)bytes, MPI_CHAR, left, 1, MPI_COMM_WORLD, &rq[0]);
            MPI_Irecv(rb + maxb, (int)bytes, MPI_CHAR, right, 2, MPI_COMM_WORLD, &rq[1]);
            MPI_Isend(sb, (int)bytes, MPI_CHAR, right, 1, MPI_COMM_WORLD, &rq[2]);
            MPI_Isend(sb + maxb, (int)bytes, MPI_CHAR, left, 2, MPI_COMM_WORLD, &rq[3]);
            MPI_Waitall(4, rq, MPI_STATUSES_IGNORE);
            if (it == reps - 1) {
                double t = (MPI_Wtime() - t0) / reps, tmax;
                MPI_Reduce(&t, &tmax, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
                if (rank == 0)
                    printf("BENCH,halo,%zu,%.2f,%.1f\n", bytes, tmax * 1e6,
                           2.0 * bytes / tmax / 1e6);
            }
        }
    }
    double v[2] = {1, 2};
    for (int it = -100; it < 5000; it++) {
        static double t0;
        if (it == 0) {
            MPI_Barrier(MPI_COMM_WORLD);
            t0 = MPI_Wtime();
        }
        MPI_Allreduce(MPI_IN_PLACE, v, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        if (it == 4999 && rank == 0) printf("BENCH,allreduce,16,%.2f,0\n", (MPI_Wtime() - t0) / 5000 * 1e6);
    }
    free(sb);
    free(rb);
    MPI_Finalize();
    return 0;
}
