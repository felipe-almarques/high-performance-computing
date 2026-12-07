# Atividade 2: multiplicação de matrizes em blocos com MPI e OpenBLAS

O programa `matmul` multiplica duas matrizes quadradas em `float`. Ele tem três versões:

| versão (`-v`) | descrição |
|---|---|
| `serial` | 1 processo, multiplicação em blocos (*tiles* `b×b×b`), sem BLAS |
| `mpi`    | SUMMA numa grade 2D de processos; multiplicação local em blocos, sem BLAS |
| `blas`   | SUMMA numa grade 2D de processos; multiplicação local com `cblas_sgemm` (OpenBLAS) |

O tamanho da matriz (`-n`), o tamanho do bloco (`-b`), o número de threads do OpenBLAS (`-t`) e a grade de processos (`-g PRxPC`) são configuráveis. O número de processos é o do `mpiexec`.

## Estrutura

```
CMakeLists.txt          build (CMake >= 3.18) e testes de corretude (ctest)
env.sh                  caminhos e ativação do ambiente Spack
spack/spack.yaml|lock   MPICH 5.0.2 (CH4+UCX), OpenBLAS 0.3.34, CMake 3.31
src/
  main.c                driver: geração, medição, verificação e saída CSV
  options.[ch]          linha de comando
  grid.[ch]             grade 2D de processos e distribuição em blocos
  matrix.[ch]           geração determinística das matrizes, alocação
  kernels.[ch]          kernel em blocos (sem BLAS) e chamada ao cblas_sgemm
  summa.[ch]            algoritmo SUMMA (difusão de painéis + produto local)
  verify.[ch]           verificação (referência em double ou teste de Freivalds)
pbs/
  spack_install.pbs     instala o ambiente Spack em um nó de computação
  build.pbs             compila, roda o ctest e uma calibração (fila testes)
  run_plan.pbs          executa um plano de experimentos em 1..N nós
  pbs_tmrsh_shell.sh    launcher do Hydra sobre o PBS TM (ver Atividade 1)
plans/                  planos de experimento (gerados por scripts/make_plans.py)
scripts/
  01_spack_setup.sh     concretiza o ambiente Spack (nó de login)
  make_plans.py         gera plans/*.txt
  analyze.py            consolida resultados, gera tabelas e gráficos
results/                saídas dos jobs (raw.log, results.csv, verify.csv), summary.csv
                        (mediana, mín., máx., CV, speedup, eficiência) e verify_all.csv
report/                 relatório (LaTeX + PDF)
```

## Compilação e execução no Lovelace

```bash
# 1. Ambiente (uma vez): MPICH/UCX/CMake são reaproveitados da Atividade 1
bash scripts/01_spack_setup.sh > results/spack_setup.log 2>&1   # concretiza
qsub pbs/spack_install.pbs                                       # instala o OpenBLAS

# 2. Compilação + testes de corretude (fila testes, 4 núcleos)
qsub pbs/build.pbs
#    ou, interativamente em um nó de computação:
source env.sh && ativ2_activate
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j 4
ctest --test-dir build --output-on-failure

# 3. Uma execução avulsa (dentro de um job)
OPENBLAS_NUM_THREADS=1 mpiexec -n 48 -bind-to core build/matmul -v blas -n 4000 -b 256 -t 1 -r 5
#    Para mais de um nó, use o launcher do PBS TM (ver pbs/run_plan.pbs):
mpiexec -launcher rsh -launcher-exec pbs/pbs_tmrsh_shell.sh -hosts nóA,nóB -ppn 48 -n 96 ...

# 4. Experimentos do relatório
python3 scripts/make_plans.py --b-serial 256 --b-mpi 128 --b-blas 256
qsub -l select=1:ncpus=48:mpiprocs=48 -l walltime=00:45:00 -v PLAN=plans/blocks.txt    pbs/run_plan.pbs
qsub -l select=1:ncpus=48:mpiprocs=48 -l walltime=01:30:00 -v PLAN=plans/1node.txt     pbs/run_plan.pbs
qsub -l select=4:ncpus=48:mpiprocs=48 -l walltime=01:00:00 -v PLAN=plans/multinode.txt pbs/run_plan.pbs
#    conferência da distribuição dos processos (nós x procs/nó impressos pelo programa)
qsub -l select=4:ncpus=48:mpiprocs=48 -l walltime=00:10:00 -v PLAN=plans/layout.txt   pbs/run_plan.pbs

# 5. Análise (na máquina local, depois de copiar results/)
python3 scripts/analyze.py
```

Um plano é um arquivo texto com uma configuração por linha:
`tag versão N bloco nós procs_por_nó threads_blas repetições verificação`.
Cada processo é fixado em `threads_blas` núcleos (`-bind-to core:T`). O número de threads do OpenBLAS é definido de duas formas: por `OPENBLAS_NUM_THREADS` e por `openblas_set_num_threads()` dentro do programa. Os planos usam 1 thread por processo, exceto no experimento híbrido.

## Opções do `matmul`

```
-v serial|mpi|blas   versão                     -n N        ordem das matrizes
-b B                 tamanho do bloco           -r R        repetições medidas (padrão 5)
-w W                 aquecimentos (padrão 1)    -t T        threads do OpenBLAS
-g PRxPC             grade de processos         -c full|freivalds|none   verificação
--tol X              tolerância relativa (padrão N·2^-24)    --tag S  rótulo na saída
```

## O que é medido

O tempo de uma repetição vai do `MPI_Barrier` inicial até o término da multiplicação no processo mais lento (máximo entre os processos). Ele inclui a difusão dos painéis e os produtos locais. Ficam de fora a alocação, a geração das matrizes, as repetições de aquecimento e a verificação. O tempo da verificação é reportado à parte, na linha `VERIFY`.

## Verificação de corretude

Os blocos de C são reunidos no processo 0, que regenera A e B e compara o resultado com uma referência:

- **`full`:** `C_ref = A·B` calculada em precisão dupla (`cblas_dgemm`). O erro é `‖C − C_ref‖_F / ‖C_ref‖_F`, e o maior erro absoluto também é reportado.
- **`freivalds`** (para N > 6000): compara `C·x` com `A·(B·x)` em double, para um vetor aleatório `x`, com custo O(N²).

A verificação passa se o erro relativo for menor ou igual a `tol = N·u`, com `u = 2⁻²⁴`. Esse valor corresponde ao limite clássico γ_N ≈ N·u para o erro de produtos internos de N termos em precisão simples.
