# Atividade 3: método de Jacobi 2D com OpenMP e CUDA

O programa resolve o método iterativo de Jacobi 2D numa malha `N × N` em `float`, incluindo as bordas. Cada ponto interno recebe a média dos quatro vizinhos, as bordas ficam constantes e o número de iterações é fixo. Há três versões:

| executável | versão (`-v`) | variantes (`-k`) |
|---|---|---|
| `jacobi_cpu`  | `seq`  | — (referência em C) |
| `jacobi_cpu`  | `omp`  | `naive`, `firsttouch`, `region` |
| `jacobi_cuda` | `cuda` | `naive`, `shared`, `coarse`, `fused2`, `graph` |

Há também dois testes de banda de memória, usados como limite superior de desempenho: `jacobi_cpu -v copy`, que faz uma cópia com OpenMP, e `jacobi_cuda -v bw`, que usa `cudaMemcpy` de dispositivo para dispositivo.

## Variantes

**OpenMP.** Cada variante acrescenta uma otimização à anterior.
- **`naive`:** usa `omp parallel for` em cada iteração, e a malha é inicializada por uma só thread.
- **`firsttouch`:** a inicialização é paralela, com a mesma distribuição de linhas usada no cálculo. Assim, cada página de memória fica no nó NUMA da thread que a usa.
- **`region`:** usa uma única região paralela em volta de todas as iterações (`omp for` com barreira implícita) e `omp simd` no laço interno.

**CUDA.** As malhas ficam na GPU durante todas as iterações.
- **`naive`:** 1 thread por ponto, lendo da memória global.
- **`shared`:** cada bloco carrega um ladrilho com halo na memória compartilhada.
- **`coarse`:** cada thread calcula `cy` pontos de uma coluna, com uma janela deslizante em registradores.
- **`fused2`:** bloqueio temporal, com 2 iterações por kernel feitas na memória compartilhada.
- **`graph`:** kernel `naive`, com as iterações capturadas num CUDA Graph.

## Estrutura

```
CMakeLists.txt     build (CMake >= 3.18) e testes de corretude (ctest)
env.sh             módulos do Lovelace (GCC 12.2.0, CMake 3.31.8, CUDA 12.8)
src/common.[ch]    opções, malha, versão sequencial, cache da referência, validação, CSV
src/jacobi_omp.*   variantes OpenMP;  src/main_cpu.c: driver da CPU
src/jacobi_cuda.*  kernels CUDA;      src/main_cuda.cu: driver da GPU
pbs/cpu.pbs        experimentos de CPU (fila parexp, 1 nó de 48 núcleos)
pbs/gpu.pbs        experimentos CUDA (fila testegpu: A100 em partição MIG 4g.20gb)
scripts/run_plan.sh   compila, roda o ctest e executa um plano (plans/*.txt)
scripts/make_plans.py gera os planos; scripts/analyze.py gera tabelas e gráficos
results/           saídas dos jobs;  report/  relatório (LaTeX + PDF)
```

## Compilação e execução no Lovelace

```bash
source env.sh                                  # carrega os módulos
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release # -DJACOBI_CUDA=OFF para só a CPU
cmake --build build -j 8
ctest --test-dir build --output-on-failure     # testes CUDA precisam de GPU

# execuções avulsas (dentro de um job)
OMP_PROC_BIND=spread OMP_PLACES=cores build/jacobi_cpu -v omp -k region -n 4096 -i 1000 -t 48
build/jacobi_cuda -v cuda -k fused2 -n 8192 -i 1000 --bx 32 --by 8

# experimentos do relatório
python3 scripts/make_plans.py
qsub -v PLAN=plans/cpu.txt        pbs/cpu.pbs
qsub -v PLAN=plans/gpu_tuning.txt pbs/gpu.pbs
qsub -v PLAN=plans/gpu_sizes.txt  pbs/gpu.pbs
python3 scripts/analyze.py                     # na máquina local, com results/ copiado
```

Para usar uma A100 inteira, e não uma partição MIG, submeta para a fila `umagpu`: `qsub -q umagpu -l select=1:ncpus=16:ngpus=1 -v PLAN=... pbs/gpu.pbs`.

## Opções

```
-v seq|omp|copy|cuda|bw   versão           -k VARIANTE    variante
-n N        ordem da malha (com bordas)     -i IT          iterações (padrão 1000)
-r R        repetições medidas (padrão 5)   -w W           aquecimentos (padrão 1)
-t T        threads OpenMP                  --bx X --by Y  bloco CUDA (padrão 32 × 8)
--cy C      linhas por thread (coarse)      --pageable     memória do host paginável
-c full|none  validação (padrão full)       --rtol/--atol  tolerâncias (1e-5 / 1e-6)
--ref-dir D   cache da referência ($JACOBI_REF_DIR)        --seed S  --tag S
```

## Medição e validação

- **Tempo medido:** só o laço das iterações. Na CPU, com `clock_gettime`; na GPU, com eventos CUDA. A inicialização fica fora. Na GPU, as cópias host→GPU e GPU→host são medidas à parte (colunas `h2d_s` e `d2h_s`).
- **Comparação com a referência:** o resultado da última repetição é comparado, ponto a ponto (todos os `N²` elementos), com a versão sequencial executada com os mesmos dados iniciais e o mesmo número de iterações.
- **Critério:** a validação passa se `|x − ref| ≤ atol + rtol·|ref|` para todo elemento. O programa informa o maior erro absoluto, o maior erro relativo, o número de elementos fora da tolerância e `OK`/`FALHOU`. O tempo da validação é reportado à parte.
- **Cache da referência:** a referência de cada `(N, iterações, semente)` é calculada uma vez e guardada em `$JACOBI_REF_DIR`.

## Resultados

| Diretório / arquivo | Conteúdo |
|---|---|
| `results/cpu_1048125/` | sequencial, banda de cópia, escalabilidade, afinidade e variantes OpenMP (plano `plans/cpu.txt`) |
| `results/gpu_tuning_1048129/` | banda da GPU, varredura de bloco e de `cy` com N = 8192 (`plans/gpu_tuning.txt`) |
| `results/gpu_sizes_1048130/` | 7 variantes CUDA × 6 tamanhos, memória fixada × paginável (`plans/gpu_sizes.txt`) |
| `results/calib_gpu*_*/` | calibrações usadas no desenvolvimento dos kernels (não entram nas figuras) |
| `results/affinity_1048143.txt` | posição de cada thread com `OMP_DISPLAY_AFFINITY=TRUE`, `OMP_PLACES=cores`, `spread`/`close` |
| `results/numa_1048139.txt` | `numactl -H` do nó `parexp` (8 domínios NUMA de 6 núcleos) |
| `results/summary.csv` | mediana, mín., máx., média, desvio, CV, GLUP/s, GB/s e speedups de cada configuração |
| `results/verify_all.csv` | validação de todas as execuções (erro máximo absoluto/relativo, elementos fora da tolerância) |
| `ativ3-*.o<job>` | saída do PBS de cada job |

Cada diretório de job contém `environment.txt` (hardware, módulos, versões), `build.log`, `ctest.log`, `plan.txt`, `raw.log`, `results.csv` (uma linha por repetição) e `verify.csv`.

Para conferir o posicionamento das threads (dentro de um job da fila `parexp`):

```bash
OMP_PLACES=cores OMP_PROC_BIND=spread OMP_DISPLAY_AFFINITY=TRUE OMP_AFFINITY_FORMAT="AFF %n %A" \
  build-cpu/jacobi_cpu -v omp -k region -n 64 -i 2 -t 32 -r 1 -w 0 -c none | grep ^AFF
```
