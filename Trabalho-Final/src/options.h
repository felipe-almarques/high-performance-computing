/*
 * Opções de linha de comando do solver (cg_bell).
 */
#ifndef OPTIONS_H
#define OPTIONS_H

typedef enum { COMM_HALO = 0, COMM_ALLGATHER } CommMode;
typedef enum { PART_ROWS = 0, PART_BLOCKS } PartMode;
typedef enum { PREC_NONE = 0, PREC_JACOBI } PrecMode;
typedef enum { CG_CLASSIC = 0, CG_SINGLE } CgVariant;
typedef enum { KER_FIXED = 0, KER_GENERIC, KER_BLAS } KernelMode;
typedef enum { REORDER_NONE = 0, REORDER_RCM } ReorderMode;

#define BELL_BMAX 64          /* maior tamanho de bloco aceito */

typedef struct {
    char matrix[1024];  /* arquivo .mtx ou gen:poisson2d:M | gen:poisson3d:M | gen:elast3d:M */
    int b;              /* tamanho do bloco (b x b) */
    double tol;         /* tolerância: ||r_k|| / ||b|| <= tol */
    int maxit;          /* máximo de iterações */
    int reps, warmup;   /* resoluções medidas e de aquecimento */
    int threads;        /* threads OpenMP por processo (0 = OMP_NUM_THREADS) */
    CommMode comm;      /* halo (só os blocos necessários) | allgather (vetor inteiro) */
    int overlap;        /* 1 = sobrepõe a troca do halo com a parte diagonal do SpMV */
    PartMode part;      /* rows (linhas de bloco iguais) | blocks (blocos não nulos iguais) */
    PrecMode prec;      /* none | jacobi (diagonal) */
    CgVariant cg;       /* classic (2 reduções/iteração) | single (Chronopoulos-Gear, 1) */
    KernelMode kernel;  /* fixed (b fixo em compilação) | generic | blas (cblas_dgemv) */
    ReorderMode reorder; /* none | rcm (Reverse Cuthill-McKee nas linhas de bloco) */
    int ell_full;       /* 1 = percorre todas as posições ELL, inclusive o preenchimento */
    int check_sym;      /* verifica a simetria da matriz lida (processo 0) */
    int affinity;       /* imprime o núcleo de cada thread */
    int setup_only;     /* só lê, distribui e monta (estatísticas do formato) */
    char tag[64];       /* rótulo livre, repetido na saída CSV */
} Options;

void options_defaults(Options *o);
/* Retorna 0 se ok, 1 se o programa deve terminar (erro ou --help). */
int options_parse(int argc, char **argv, Options *o, int rank);

const char *comm_name(CommMode m);
const char *part_name(PartMode m);
const char *prec_name(PrecMode m);
const char *cg_name(CgVariant m);
const char *kernel_name(KernelMode m);
const char *reorder_name(ReorderMode m);

#endif
