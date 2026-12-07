#include "options.h"

#include <getopt.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void options_defaults(Options *o)
{
    memset(o, 0, sizeof(*o));
    strcpy(o->matrix, "gen:poisson3d:32");
    o->b = 1;
    o->tol = 1e-8;
    o->maxit = 20000;
    o->reps = 3;
    o->warmup = 0;
    o->threads = 0;
    o->comm = COMM_HALO;
    o->overlap = 1;
    o->part = PART_BLOCKS;
    o->prec = PREC_NONE;
    o->cg = CG_CLASSIC;
    o->kernel = KER_FIXED;
    o->ell_full = 0;
    o->reorder = REORDER_RCM;
    strcpy(o->tag, "-");
}

const char *comm_name(CommMode m) { return m == COMM_HALO ? "halo" : "allgather"; }
const char *part_name(PartMode m) { return m == PART_ROWS ? "rows" : "blocks"; }
const char *prec_name(PrecMode m) { return m == PREC_NONE ? "none" : "jacobi"; }
const char *cg_name(CgVariant m) { return m == CG_CLASSIC ? "classic" : "single"; }
const char *reorder_name(ReorderMode m) { return m == REORDER_RCM ? "rcm" : "none"; }
const char *kernel_name(KernelMode m)
{
    return m == KER_FIXED ? "fixed" : (m == KER_GENERIC ? "generic" : "blas");
}

static void usage(const char *prog)
{
    printf(
        "uso: mpiexec -n P %s [opções]\n"
        "  -m, --matrix ARQ      matriz .mtx (Matrix Market) ou gerada:\n"
        "                        gen:poisson2d:M (M^2 linhas, 5 pontos)\n"
        "                        gen:poisson3d:M (M^3 linhas, 7 pontos)\n"
        "                        gen:elast3d:M   (3 M^3 linhas, blocos 3x3)\n"
        "  -b, --block B         tamanho do bloco B x B (1..%d, padrão 1)\n"
        "      --tol T           tolerância ||r||/||b|| (padrão 1e-8)\n"
        "      --maxit K         máximo de iterações (padrão 20000)\n"
        "  -r, --reps R          resoluções medidas (padrão 3)\n"
        "  -w, --warmup W        resoluções de aquecimento (padrão 0)\n"
        "  -t, --threads T       threads OpenMP por processo\n"
        "      --comm halo|allgather      troca do vetor no SpMV (padrão halo)\n"
        "      --overlap 0|1              sobrepor comunicação e cálculo (padrão 1)\n"
        "      --part rows|blocks         balanceamento das linhas de bloco (padrão blocks)\n"
        "      --prec none|jacobi         pré-condicionador (padrão none)\n"
        "      --cg classic|single        variante do CG (padrão classic)\n"
        "      --kernel fixed|generic|blas  kernel do bloco (padrão fixed)\n"
        "      --reorder none|rcm         reordenação RCM das linhas de bloco (padrão rcm)\n"
        "      --ell trim|full            percorrer só os blocos reais (trim) ou toda\n"
        "                                 a largura ELL, com o preenchimento (full)\n"
        "      --check-sym                verifica a simetria da matriz lida\n"
        "      --affinity                 imprime o núcleo de cada thread\n"
        "      --setup-only               só monta a matriz (sem resolver)\n"
        "      --tag TEXTO                rótulo repetido na saída\n",
        prog, BELL_BMAX);
}

static int pick(const char *arg, const char *const *names, int n, int *out, const char *opt,
                int rank)
{
    for (int i = 0; i < n; i++)
        if (strcmp(arg, names[i]) == 0) { *out = i; return 0; }
    if (rank == 0) fprintf(stderr, "valor inválido para %s: %s\n", opt, arg);
    return 1;
}

int options_parse(int argc, char **argv, Options *o, int rank)
{
    enum { O_TOL = 1000, O_MAXIT, O_COMM, O_OVERLAP, O_PART, O_PREC, O_CG, O_KERNEL, O_ELL,
           O_CHECKSYM, O_AFF, O_TAG, O_SETUP, O_REORDER };
    static const struct option longopts[] = {
        {"matrix", required_argument, 0, 'm'}, {"block", required_argument, 0, 'b'},
        {"tol", required_argument, 0, O_TOL},  {"maxit", required_argument, 0, O_MAXIT},
        {"reps", required_argument, 0, 'r'},   {"warmup", required_argument, 0, 'w'},
        {"threads", required_argument, 0, 't'}, {"comm", required_argument, 0, O_COMM},
        {"overlap", required_argument, 0, O_OVERLAP}, {"part", required_argument, 0, O_PART},
        {"prec", required_argument, 0, O_PREC}, {"cg", required_argument, 0, O_CG},
        {"kernel", required_argument, 0, O_KERNEL}, {"ell", required_argument, 0, O_ELL},
        {"reorder", required_argument, 0, O_REORDER},
        {"check-sym", no_argument, 0, O_CHECKSYM}, {"affinity", no_argument, 0, O_AFF},
        {"setup-only", no_argument, 0, O_SETUP},
        {"tag", required_argument, 0, O_TAG}, {"help", no_argument, 0, 'h'}, {0, 0, 0, 0}};
    static const char *const comms[] = {"halo", "allgather"};
    static const char *const parts[] = {"rows", "blocks"};
    static const char *const precs[] = {"none", "jacobi"};
    static const char *const cgs[] = {"classic", "single"};
    static const char *const kerns[] = {"fixed", "generic", "blas"};
    static const char *const ells[] = {"trim", "full"};
    static const char *const reorders[] = {"none", "rcm"};
    int c, v = 0, err = 0;
    opterr = (rank == 0);
    while ((c = getopt_long(argc, argv, "m:b:r:w:t:h", longopts, NULL)) != -1) {
        switch (c) {
        case 'm': snprintf(o->matrix, sizeof(o->matrix), "%s", optarg); break;
        case 'b': o->b = atoi(optarg); break;
        case O_TOL: o->tol = atof(optarg); break;
        case O_MAXIT: o->maxit = atoi(optarg); break;
        case 'r': o->reps = atoi(optarg); break;
        case 'w': o->warmup = atoi(optarg); break;
        case 't': o->threads = atoi(optarg); break;
        case O_COMM: err |= pick(optarg, comms, 2, &v, "--comm", rank); o->comm = v; break;
        case O_OVERLAP: o->overlap = atoi(optarg) != 0; break;
        case O_PART: err |= pick(optarg, parts, 2, &v, "--part", rank); o->part = v; break;
        case O_PREC: err |= pick(optarg, precs, 2, &v, "--prec", rank); o->prec = v; break;
        case O_CG: err |= pick(optarg, cgs, 2, &v, "--cg", rank); o->cg = v; break;
        case O_KERNEL: err |= pick(optarg, kerns, 3, &v, "--kernel", rank); o->kernel = v; break;
        case O_ELL: err |= pick(optarg, ells, 2, &v, "--ell", rank); o->ell_full = v; break;
        case O_CHECKSYM: o->check_sym = 1; break;
        case O_AFF: o->affinity = 1; break;
        case O_SETUP: o->setup_only = 1; break;
        case O_REORDER: err |= pick(optarg, reorders, 2, &v, "--reorder", rank); o->reorder = v; break;
        case O_TAG: snprintf(o->tag, sizeof(o->tag), "%s", optarg); break;
        case 'h': if (rank == 0) usage(argv[0]); return 1;
        default: err = 1;
        }
    }
    if (o->b < 1 || o->b > BELL_BMAX) {
        if (rank == 0) fprintf(stderr, "bloco deve estar em 1..%d\n", BELL_BMAX);
        err = 1;
    }
    if (o->tol <= 0 || o->maxit < 1 || o->reps < 1 || o->warmup < 0) {
        if (rank == 0) fprintf(stderr, "tol, maxit, reps ou warmup inválidos\n");
        err = 1;
    }
#ifndef HAVE_CBLAS
    if (o->kernel == KER_BLAS) {
        if (rank == 0) fprintf(stderr, "--kernel blas: programa compilado sem CBLAS\n");
        err = 1;
    }
#endif
    if (err && rank == 0) fprintf(stderr, "use --help para ver as opções\n");
    return err;
}
