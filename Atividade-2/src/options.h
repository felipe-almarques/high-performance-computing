/**
 * @file options.h
 * @brief Opções de linha de comando do programa de multiplicação de matrizes.
 */
#ifndef MATMUL_OPTIONS_H
#define MATMUL_OPTIONS_H

/** Versão do algoritmo a executar. */
typedef enum {
    VERSION_SERIAL = 0, /**< 1 processo, multiplicação em blocos sem BLAS        */
    VERSION_MPI,        /**< SUMMA com MPI, multiplicação local em blocos sem BLAS */
    VERSION_MPI_BLAS    /**< SUMMA com MPI, multiplicação local com cblas_sgemm    */
} Version;

/** Modo de verificação de corretude (executado após as medições, fora do tempo). */
typedef enum {
    VERIFY_NONE = 0,  /**< sem verificação                                          */
    VERIFY_FULL,      /**< compara C com a referência C_ref = A*B calculada em double */
    VERIFY_FREIVALDS  /**< compara C*x com A*(B*x) em double, para x aleatório (O(N^2)) */
} VerifyMode;

typedef struct {
    Version version;
    VerifyMode verify;
    int n;            /**< ordem das matrizes (N x N)                          */
    int block;        /**< tamanho do bloco b (painel do SUMMA e tile do kernel) */
    int reps;         /**< repetições medidas                                  */
    int warmup;       /**< repetições de aquecimento (não medidas)             */
    int threads;      /**< threads do OpenBLAS por processo                    */
    int grid_rows;    /**< pr (0 = automático, MPI_Dims_create)                */
    int grid_cols;    /**< pc (0 = automático)                                 */
    double tol;       /**< tolerância relativa (<= 0: padrão N * 2^-24)        */
    char tag[32];     /**< rótulo do experimento, repetido na saída            */
} Options;

/**
 * Lê as opções de argc/argv. Em caso de erro ou --help, imprime a ajuda (apenas
 * se @p verbose) e retorna != 0.
 */
int options_parse(int argc, char **argv, Options *opt, int verbose);

const char *version_name(Version v);
const char *verify_name(VerifyMode m);

#endif
