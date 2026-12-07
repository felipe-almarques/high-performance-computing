/**
 * @file common.c
 * @brief Opções, malha, versão sequencial, referência, validação e saída CSV.
 */
#define _POSIX_C_SOURCE 200809L
#include "common.h"

#include <errno.h>
#include <getopt.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

/* ------------------------------------------------------------------------------ */
/* Opções                                                                          */
/* ------------------------------------------------------------------------------ */
static void usage(const char *prog)
{
    fprintf(stderr,
            "uso: %s -v VERSÃO [-k VARIANTE] [opções]\n"
            "  -v seq|omp|copy (CPU)  cuda|bw (GPU)   versão\n"
            "  -k VARIANTE        omp: naive|firsttouch|region\n"
            "                     cuda: naive|shared|shared_rt|coarse|fused2|"
            "fused2_rt|graph\n"
            "  -n N               ordem da malha com bordas (padrão 1024)\n"
            "  -i IT              iterações (padrão 1000)\n"
            "  -r R               repetições medidas (padrão 5)\n"
            "  -w W               aquecimentos (padrão 1)\n"
            "  -t T               threads OpenMP (padrão: OMP_NUM_THREADS)\n"
            "  --bx X --by Y      bloco CUDA (padrão 32 x 8)\n"
            "  --cy C             linhas por thread na variante coarse (padrão 8)\n"
            "  --pageable         memória do host paginável (padrão: fixada)\n"
            "  -c full|none       validação contra a sequencial (padrão full)\n"
            "  --rtol R --atol A  tolerâncias (padrão 1e-5 e 1e-6)\n"
            "  --ref-dir DIR      cache da referência (padrão $JACOBI_REF_DIR ou ref)\n"
            "  --seed S --tag S\n",
            prog);
    exit(2);
}

void options_parse(Options *o, int argc, char **argv, const char *prog)
{
    memset(o, 0, sizeof *o);
    strcpy(o->version, "seq");
    strcpy(o->variant, "-");
    o->n = 1024;
    o->iters = 1000;
    o->reps = 5;
    o->warmup = 1;
    o->bx = 32;
    o->by = 8;
    o->cy = 8;
    o->pinned = 1;
    o->check = 1;
    o->rtol = 1e-5;
    o->atol = 1e-6;
    o->seed = 1;
    const char *env_ref = getenv("JACOBI_REF_DIR");
    snprintf(o->ref_dir, sizeof o->ref_dir, "%s", env_ref ? env_ref : "ref");
    strcpy(o->tag, "run");

    enum { OPT_BX = 256, OPT_BY, OPT_CY, OPT_PAGEABLE, OPT_RTOL, OPT_ATOL, OPT_REF, OPT_SEED,
           OPT_TAG };
    static const struct option longopts[] = {
        {"bx", required_argument, 0, OPT_BX},       {"by", required_argument, 0, OPT_BY},
        {"cy", required_argument, 0, OPT_CY},       {"pageable", no_argument, 0, OPT_PAGEABLE},
        {"rtol", required_argument, 0, OPT_RTOL},   {"atol", required_argument, 0, OPT_ATOL},
        {"ref-dir", required_argument, 0, OPT_REF}, {"seed", required_argument, 0, OPT_SEED},
        {"tag", required_argument, 0, OPT_TAG},     {0, 0, 0, 0}};
    int c;
    while ((c = getopt_long(argc, argv, "v:k:n:i:r:w:t:c:h", longopts, NULL)) != -1) {
        switch (c) {
        case 'v': snprintf(o->version, sizeof o->version, "%s", optarg); break;
        case 'k': snprintf(o->variant, sizeof o->variant, "%s", optarg); break;
        case 'n': o->n = atoi(optarg); break;
        case 'i': o->iters = atoi(optarg); break;
        case 'r': o->reps = atoi(optarg); break;
        case 'w': o->warmup = atoi(optarg); break;
        case 't': o->threads = atoi(optarg); break;
        case 'c':
            if (!strcmp(optarg, "full")) o->check = 1;
            else if (!strcmp(optarg, "none")) o->check = 0;
            else usage(prog);
            break;
        case OPT_BX: o->bx = atoi(optarg); break;
        case OPT_BY: o->by = atoi(optarg); break;
        case OPT_CY: o->cy = atoi(optarg); break;
        case OPT_PAGEABLE: o->pinned = 0; break;
        case OPT_RTOL: o->rtol = atof(optarg); break;
        case OPT_ATOL: o->atol = atof(optarg); break;
        case OPT_REF: snprintf(o->ref_dir, sizeof o->ref_dir, "%s", optarg); break;
        case OPT_SEED: o->seed = strtoul(optarg, NULL, 10); break;
        case OPT_TAG: snprintf(o->tag, sizeof o->tag, "%s", optarg); break;
        default: usage(prog);
        }
    }
    if (o->n < 3 || o->iters < 0 || o->reps < 1 || o->warmup < 0 || o->threads < 0 ||
        o->bx < 1 || o->by < 1 || o->bx * o->by > 1024 || o->cy < 1)
        usage(prog);
}

/* ------------------------------------------------------------------------------ */
/* Malha                                                                           */
/* ------------------------------------------------------------------------------ */
real *grid_alloc(int n)
{
    void *p = NULL;
    if (posix_memalign(&p, 64, sizeof(real) * (size_t)n * n) != 0) {
        fprintf(stderr, "ERRO: sem memória para malha %d x %d\n", n, n);
        exit(1);
    }
    return (real *)p; /* sem tocar nas páginas: a inicialização define o nó NUMA */
}

void grid_free(real *u) { free(u); }

/** splitmix64: hash de 64 bits usado para gerar os dados iniciais. */
static inline uint64_t mix64(uint64_t x)
{
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

void grid_init_rows(real *u, int n, unsigned long seed, int i0, int i1)
{
    for (int i = i0; i < i1; i++) {
        real *row = u + (size_t)i * n;
        for (int j = 0; j < n; j++) {
            uint64_t h = mix64(((uint64_t)seed << 48) ^ ((uint64_t)i << 24) ^ (uint64_t)j);
            row[j] = (real)(h >> 40) * (1.0f / 16777216.0f); /* 24 bits: exato em float */
        }
    }
}

void grid_init(real *u, int n, unsigned long seed) { grid_init_rows(u, n, seed, 0, n); }

double wtime(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

/* ------------------------------------------------------------------------------ */
/* Versão sequencial (referência)                                                  */
/* ------------------------------------------------------------------------------ */
real *jacobi_seq(real *u, real *v, int n, int iters)
{
    for (int it = 0; it < iters; it++) {
        for (int i = 1; i < n - 1; i++) {
            for (int j = 1; j < n - 1; j++) {
                const size_t c = (size_t)i * n + j;
                v[c] = 0.25f * (((u[c - n] + u[c + n]) + u[c - 1]) + u[c + 1]);
            }
        }
        real *t = u;
        u = v;
        v = t;
    }
    return u;
}

double glups(int n, int iters, double t)
{
    return (double)(n - 2) * (n - 2) * iters / t * 1e-9;
}

/* ------------------------------------------------------------------------------ */
/* Validação                                                                       */
/* ------------------------------------------------------------------------------ */
VerifyResult verify(const real *x, const real *ref, int n, double rtol, double atol)
{
    VerifyResult r = {0.0, 0.0, 0, 1};
    const size_t total = (size_t)n * n;
    for (size_t k = 0; k < total; k++) {
        const double a = x[k], b = ref[k], d = fabs(a - b);
        if (!(d <= atol + rtol * fabs(b))) r.nfail++; /* NaN também falha */
        if (d != d) {
            r.max_abs = r.max_rel = NAN;
            continue;
        }
        if (d > r.max_abs) r.max_abs = d;
        if (b != 0.0 && d / fabs(b) > r.max_rel) r.max_rel = d / fabs(b);
    }
    r.ok = r.nfail == 0;
    return r;
}

/* ------------------------------------------------------------------------------ */
/* Cache da referência                                                             */
/* ------------------------------------------------------------------------------ */
typedef struct {
    char magic[8];
    int32_t n, iters;
    uint64_t seed;
} RefHeader;

static void ref_path(const Options *o, char *buf, size_t len)
{
    snprintf(buf, len, "%s/jacobi_ref_n%d_it%d_s%lu.bin", o->ref_dir, o->n, o->iters,
             o->seed);
}

static real *ref_load(const Options *o)
{
    char path[640];
    ref_path(o, path, sizeof path);
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    RefHeader h;
    real *u = NULL;
    if (fread(&h, sizeof h, 1, f) == 1 && !memcmp(h.magic, "JACREF1", 8) && h.n == o->n &&
        h.iters == o->iters && h.seed == o->seed) {
        u = grid_alloc(o->n);
        if (fread(u, sizeof(real), (size_t)o->n * o->n, f) != (size_t)o->n * o->n) {
            grid_free(u);
            u = NULL;
        }
    }
    fclose(f);
    return u;
}

void reference_save(const Options *o, const real *u)
{
    char path[640], tmp[700];
    ref_path(o, path, sizeof path);
    if (access(path, R_OK) == 0) return;
    if (mkdir(o->ref_dir, 0755) != 0 && errno != EEXIST) {
        fprintf(stderr, "AVISO: não foi possível criar %s\n", o->ref_dir);
        return;
    }
    snprintf(tmp, sizeof tmp, "%s.tmp%ld", path, (long)getpid());
    FILE *f = fopen(tmp, "wb");
    if (!f) return;
    RefHeader h = {"JACREF1", o->n, o->iters, o->seed};
    int ok = fwrite(&h, sizeof h, 1, f) == 1 &&
             fwrite(u, sizeof(real), (size_t)o->n * o->n, f) == (size_t)o->n * o->n;
    ok = (fclose(f) == 0) && ok;
    if (ok) rename(tmp, path); /* atômico: outro job nunca lê um arquivo pela metade */
    else remove(tmp);
}

real *reference_get(const Options *o, double *t_ref, const char **source)
{
    const double t0 = wtime();
    real *ref = ref_load(o);
    *source = "cache";
    if (!ref) {
        real *u = grid_alloc(o->n), *v = grid_alloc(o->n);
        grid_init(u, o->n, o->seed);
        grid_init(v, o->n, o->seed);
        real *res = jacobi_seq(u, v, o->n, o->iters);
        reference_save(o, res);
        if (res == u) {
            ref = u;
            grid_free(v);
        } else {
            ref = v;
            grid_free(u);
        }
        *source = "calculada";
    }
    *t_ref = wtime() - t0;
    return ref;
}

/* ------------------------------------------------------------------------------ */
/* Saída CSV                                                                       */
/* ------------------------------------------------------------------------------ */
void print_info_common(const Options *o, const char *prog)
{
    char host[128] = "?";
    gethostname(host, sizeof host);
    printf("INFO,prog=%s,tag=%s,version=%s,variant=%s,n=%d,iters=%d,reps=%d,warmup=%d,"
           "seed=%lu,rtol=%g,atol=%g,host=%s,cc=%s\n",
           prog, o->tag, o->version, o->variant, o->n, o->iters, o->reps, o->warmup, o->seed,
           o->rtol, o->atol, host, __VERSION__);
}

void print_header(void)
{
    printf("HEADER,tag,version,variant,n,iters,threads,bind,bx,by,cy,pinned,rep,time_s,"
           "glups,gbs,h2d_s,d2h_s\n");
}

void print_result(const Options *o, int threads, const char *bind, int rep, double t,
                  double h2d, double d2h)
{
    const double g = glups(o->n, o->iters, t);
    printf("RESULT,%s,%s,%s,%d,%d,%d,%s,%d,%d,%d,%d,%d,%.6f,%.4f,%.3f,%.6f,%.6f\n", o->tag,
           o->version, o->variant, o->n, o->iters, threads, bind, o->bx, o->by, o->cy,
           o->pinned, rep, t, g, 8.0 * g, h2d, d2h);
    fflush(stdout);
}

void print_verify(const Options *o, int threads, const char *bind, VerifyResult r,
                  double t_verify, double t_ref, const char *source)
{
    printf("VERIFY,%s,%s,%s,%d,%d,%d,%s,%d,%d,%d,%.3e,%.3e,%ld,%s,%.3f,%.3f,%s\n", o->tag,
           o->version, o->variant, o->n, o->iters, threads, bind, o->bx, o->by, o->cy,
           r.max_abs, r.max_rel, r.nfail, r.ok ? "OK" : "FALHOU", t_verify, t_ref, source);
    fflush(stdout);
}
