/**
 * @file options.c
 * @brief Leitura das opções de linha de comando.
 */
#include "options.h"

#include <getopt.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *USAGE =
    "Uso: matmul [opções]\n"
    "  -v, --version V     serial | mpi | blas            (padrão: mpi)\n"
    "  -n, --size N        ordem das matrizes N x N        (padrão: 2000)\n"
    "  -b, --block B       tamanho do bloco                (padrão: 128)\n"
    "  -r, --reps R        repetições medidas              (padrão: 5)\n"
    "  -w, --warmup W      repetições de aquecimento       (padrão: 1)\n"
    "  -t, --threads T     threads do OpenBLAS por processo (padrão: 1)\n"
    "  -g, --grid PRxPC    grade de processos              (padrão: automática)\n"
    "  -c, --verify M      none | full | freivalds         (padrão: full)\n"
    "      --tol X         tolerância relativa             (padrão: N * 2^-24)\n"
    "      --tag S         rótulo do experimento (saída)   (padrão: run)\n"
    "  -h, --help\n";

const char *version_name(Version v)
{
    switch (v) {
    case VERSION_SERIAL:   return "serial";
    case VERSION_MPI:      return "mpi";
    case VERSION_MPI_BLAS: return "blas";
    }
    return "?";
}

const char *verify_name(VerifyMode m)
{
    switch (m) {
    case VERIFY_NONE:      return "none";
    case VERIFY_FULL:      return "full";
    case VERIFY_FREIVALDS: return "freivalds";
    }
    return "?";
}

static int parse_positive(const char *s, int *out)
{
    char *end;
    long v = strtol(s, &end, 10);
    if (*end != '\0' || v <= 0 || v > 1000000000L) return -1;
    *out = (int)v;
    return 0;
}

int options_parse(int argc, char **argv, Options *opt, int verbose)
{
    *opt = (Options){.version = VERSION_MPI, .verify = VERIFY_FULL, .n = 2000,
                     .block = 128, .reps = 5, .warmup = 1, .threads = 1,
                     .tol = 0.0, .tag = "run"};
    static const struct option longopts[] = {
        {"version", required_argument, 0, 'v'}, {"size", required_argument, 0, 'n'},
        {"block", required_argument, 0, 'b'},   {"reps", required_argument, 0, 'r'},
        {"warmup", required_argument, 0, 'w'},  {"threads", required_argument, 0, 't'},
        {"grid", required_argument, 0, 'g'},    {"verify", required_argument, 0, 'c'},
        {"tol", required_argument, 0, 'T'},     {"tag", required_argument, 0, 'L'},
        {"help", no_argument, 0, 'h'},          {0, 0, 0, 0}};

    int c, err = 0;
    optind = 1;
    while (!err && (c = getopt_long(argc, argv, "v:n:b:r:w:t:g:c:h", longopts, NULL)) != -1) {
        switch (c) {
        case 'v':
            if (!strcmp(optarg, "serial")) opt->version = VERSION_SERIAL;
            else if (!strcmp(optarg, "mpi")) opt->version = VERSION_MPI;
            else if (!strcmp(optarg, "blas") || !strcmp(optarg, "mpi-blas")) opt->version = VERSION_MPI_BLAS;
            else err = 1;
            break;
        case 'n': err = parse_positive(optarg, &opt->n); break;
        case 'b': err = parse_positive(optarg, &opt->block); break;
        case 'r': err = parse_positive(optarg, &opt->reps); break;
        case 'w': opt->warmup = atoi(optarg); err = opt->warmup < 0; break;
        case 't': err = parse_positive(optarg, &opt->threads); break;
        case 'g': err = sscanf(optarg, "%dx%d", &opt->grid_rows, &opt->grid_cols) != 2
                        || opt->grid_rows <= 0 || opt->grid_cols <= 0; break;
        case 'c':
            if (!strcmp(optarg, "none")) opt->verify = VERIFY_NONE;
            else if (!strcmp(optarg, "full")) opt->verify = VERIFY_FULL;
            else if (!strcmp(optarg, "freivalds")) opt->verify = VERIFY_FREIVALDS;
            else err = 1;
            break;
        case 'T': opt->tol = atof(optarg); break;
        case 'L': snprintf(opt->tag, sizeof opt->tag, "%s", optarg); break;
        default:  err = 1; break; /* inclui -h */
        }
    }
    if (!err && optind < argc) err = 1;
    if (err && verbose) fputs(USAGE, stderr);
    return err;
}
