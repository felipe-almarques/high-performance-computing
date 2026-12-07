# Trabalho final — Gradiente Conjugado distribuído com Block ELLPACK

Resolve `A x = b` (A esparsa, simétrica e definida positiva) pelo método do
Gradiente Conjugado, com a matriz armazenada em **Block ELLPACK** (blocos
`b x b` densos), **MPI** entre processos/nós e **OpenMP** dentro de cada
processo (BLAS opcional no produto bloco-vetor). O relatório está em
`report/relatorio.pdf`.

## Estrutura

| Caminho | Conteúdo |
|---|---|
| `src/main.c` | etapas, medição de tempos, validação e saída CSV |
| `src/matrix.c` | leitura Matrix Market (simétrica com metade inferior **ou** superior, geral, `real/integer/pattern`), geradores de matrizes, COO → CSR |
| `src/reorder.c` | Reverse Cuthill–McKee no grafo de blocos (permuta linhas de bloco inteiras) |
| `src/dist.c` | partição 1D, distribuição, montagem do BELL local (parte própria e parte fantasma), halo e SpMV distribuído |
| `src/bell.c` | formato Block ELLPACK e kernels do produto (b fixo em compilação, genérico e `cblas_dgemv`) |
| `src/solver.c` | CG clássico (2 reduções/iteração), CG de Chronopoulos–Gear (1 redução), Jacobi, estimativa de κ(A) |
| `tests/` | matrizes de teste (a mesma matriz SPD guardada como metade inferior, superior e completa; arquivo inválido) e microbenchmark MPI |
| `pbs/` | jobs PBS: compilação + testes, execução de planos, microbenchmarks |
| `scripts/` | download das matrizes, geração dos planos, análise e gráficos |
| `plans/` | planos de experimentos executados |
| `results/` | saídas brutas (`raw.log`) e CSVs de todos os experimentos |
| `spack/` | ambiente Spack (MPICH + UCX + OpenBLAS + CMake), o mesmo da Atividade 2 |

## Dependências

- Compilador C11 com OpenMP (GCC 8.5 no Lovelace), CMake ≥ 3.18.
- MPI (usado: MPICH 5.0.2, dispositivo CH4/UCX, UCX 1.23).
- Opcional: OpenBLAS/CBLAS (`--kernel blas`); sem ele o kernel BLAS é desativado.
- Python 3 com pandas/matplotlib (apenas para `scripts/analyze.py`).

No Lovelace o ambiente é criado pelo Spack (`spack/spack.yaml`, `spack/spack.lock`);
`env.sh` define os caminhos e a função `tf_activate`.

## Compilação e testes

```bash
source env.sh && tf_activate
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 8
ctest --test-dir build --output-on-failure   # 21 testes, 1 a 4 processos MPI
```

ou, num nó de computação: `qsub pbs/build.pbs`.

## Execução

```bash
mpiexec -n 48 -bind-to core build/cg_bell -m /work/$USER/suitesparse/consph/consph.mtx -b 3
mpiexec -n 8 -bind-to core:6 build/cg_bell -m gen:elast3d:64 -b 3 -t 6 -r 3
```

Principais opções (`cg_bell -h` lista todas):

| Opção | Padrão | Significado |
|---|---|---|
| `-m ARQ.mtx` ou `-m gen:TIPO:M` | `gen:poisson3d:32` | matriz Matrix Market ou gerada: `poisson2d`, `poisson3d` (7 pontos), `elast3d` (3 graus de liberdade por nó, blocos 3x3) |
| `-b B` | 1 | tamanho do bloco (1 a 64; 1–8, 10, 12, 16 com kernel especializado) |
| `--tol T` | 1e-8 | parada: `‖r_k‖/‖b‖ ≤ T` |
| `--maxit N` | 20000 | máximo de iterações |
| `-r R`, `-w W` | 3, 0 | resoluções medidas e de aquecimento |
| `-t T` | `OMP_NUM_THREADS` | threads OpenMP por processo |
| `--reorder none\|rcm` | rcm | reordenação RCM das linhas de bloco |
| `--part rows\|blocks` | blocks | partição: linhas de bloco iguais ou blocos não nulos iguais |
| `--comm halo\|allgather` | halo | troca só dos blocos necessários ou `MPI_Allgatherv` do vetor |
| `--overlap 0\|1` | 1 | sobrepõe a troca do halo com a parte própria do SpMV |
| `--cg classic\|single` | classic | CG clássico ou de Chronopoulos–Gear (1 redução por iteração) |
| `--prec none\|jacobi` | none | pré-condicionador |
| `--kernel fixed\|generic\|blas` | fixed | kernel do bloco |
| `--ell trim\|full` | trim | percorre só os blocos reais ou toda a largura ELL |
| `--check-sym`, `--affinity`, `--setup-only`, `--tag` | | diagnóstico |

A solução conhecida é `x*_i = 1 + 0,5 sen(0,5 i)` (índice original) e `b = A x*`
é calculado em CSR. A saída tem linhas CSV com cabeçalho:
`SETUP` (tempos de leitura, CSR, reordenação, partição, distribuição e montagem;
preenchimento; memória; halo), `RESULT` (uma por resolução: iterações, tempo total,
tempo por iteração, decomposição em SpMV/halo/reduções/vetores, resíduo) e
`VERIFY` (resíduo verdadeiro `‖b−Ax‖/‖b‖`, erro relativo e máximo em relação a
`x*`, κ(A) estimado pelos coeficientes do CG e a cota `κ·resíduo`). O código de
saída é 3 se a validação falhar.

**Ambiente MPI.** `env.sh` define `UCX_TLS=self,sm,ud_x` (padrão de todos os
experimentos). Na seleção padrão o UCX divide as mensagens grandes *dentro do nó*
entre o CMA e a placa InfiniBand (loopback); com 48 processos por nó a placa vira o
gargalo (ver relatório e `results/mpibench*.txt`). Entre nós, com centenas de
processos, o UD tem latência maior que o RC; a melhor seleção medida para vários nós
(até 4,8 vezes mais rápida com 128 processos por nó) é

```bash
export UCX_TLS=self,sm,rc_x UCX_MAX_RNDV_LANES=1 UCX_CMA_BW=100000MBs
```

(RC entre nós e uma única via de *rendezvous*, o CMA, dentro do nó).

## Reprodução dos experimentos (Lovelace, PBS)

```bash
bash scripts/get_matrices.sh             # baixa as matrizes de matrices.txt (nó de login)
qsub pbs/build.pbs                       # compila e testa
python3 scripts/make_plans.py            # gera plans/*.txt
qsub -l select=1:ncpus=48:mpiprocs=48 -l walltime=00:50:00 -v PLAN=plans/node.txt pbs/run_plan.pbs
qsub -l select=1:ncpus=48:mpiprocs=48 -l walltime=00:45:00 -v PLAN=plans/opt.txt  pbs/run_plan.pbs
qsub -q paralela -l select=4:ncpus=128:mpiprocs=128 -l walltime=00:50:00 -v PLAN=plans/multi128.txt pbs/run_plan.pbs
qsub -q paralela -l select=4:ncpus=128:mpiprocs=128 -l walltime=00:45:00 -v PLAN=plans/multi128rc.txt pbs/run_plan.pbs
qsub -l select=4:ncpus=48:mpiprocs=48 -l walltime=00:45:00 -v PLAN=plans/multi.txt pbs/run_plan.pbs
qsub pbs/mpibench.pbs; qsub pbs/mpibench2.pbs   # diagnóstico do UCX (parexp, 1 e 2 nós)
qsub pbs/mpibench3.pbs                          # UD x RC entre nós (paralela, 2 nós)
python3 scripts/analyze.py               # results/summary.csv, report/figures, report/tables
cd report && pdflatex relatorio.tex && pdflatex relatorio.tex
```

Jobs executados (diretórios em `results/`): `node_1048209` (1 nó), `opt_1048210`
(blocos, kernels e variantes), `multi128_1048214` e `multi128rc_1048242` (`paralela`,
até 4 nós), `multi_1048211` (`parexp`, até 4 nós; as linhas de 8 nós do plano foram
puladas por falta de nós livres). `results/ucx_padrao/` guarda as primeiras execuções,
feitas com a seleção padrão do UCX antes do diagnóstico; elas não entram na análise.

Cada linha de plano é `tag matriz bloco nós procs_por_nó threads repetições [opções]`;
`spread` espalha os processos pelos 8 domínios NUMA e `VAR=valor` define uma
variável de ambiente só naquela execução.

## Matrizes

Da SuiteSparse Matrix Collection (filtros *Symmetric* e *Positive Definite: Yes*),
usadas nos experimentos:

| Matriz | n | nnz | nnz/linha | bloco natural |
|---|---|---|---|---|
| Williams/consph | 83 334 | 6 010 480 | 72 | 3 |
| Oberwolfach/boneS01 | 127 224 | 6 715 152 | 53 | 3 |
| Schmid/thermal2 | 1 228 045 | 8 580 313 | 7 | 1 |

e geradas pelo código: `gen:elast3d:64` (n = 786 432, 16,3 M nnz, 21 por linha, blocos 3x3),
`gen:poisson3d:128` (n = 2 097 152, 14,6 M nnz) e `gen:elast3d:96`
(n = 2 654 208, 55,2 M nnz, só nos experimentos entre nós). As demais matrizes de
`matrices.txt` foram usadas na calibração (`results/calib_*`): a `audikw_1` não
converge sem pré-condicionador em 20 000 iterações.
