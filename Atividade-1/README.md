# Atividade 1: MPICH + UCX no host (Spack) e em contêiner (HPCCM/Apptainer)

Este diretório compara `osu_bw` e `osu_latency` entre dois nós do cluster Lovelace
(CENAPAD-SP) em duas formas de execução:

- **nativa:** MPICH 5.0.2 (CH4 + UCX 1.23.0) e OSU Micro-Benchmarks 7.5.3 instalados com Spack;
- **em contêiner:** as mesmas versões numa imagem Apptainer gerada por uma receita HPCCM
  (Ubuntu 24.04 + rdma-core 48.0), lançada pelo `mpiexec` (Hydra) do host.

O relatório explica as escolhas (versões, ausência do MLNX_OFED no cluster, alvo
`zen`, launcher PBS TM) e analisa os resultados.

## Estrutura

| Caminho | Conteúdo |
|---|---|
| `env.sh` | Versões e caminhos usados por todos os scripts (ler com `source`) |
| `spack/spack.yaml`, `spack/spack.lock` | Ambiente Spack e a especificação concretizada |
| `spack/repo/` | Repositório overlay do Spack com o `rdma-core` 48.0 (mesma versão do cluster) |
| `container/osu_mpich_ucx.py` | Receita HPCCM |
| `container/osu_mpich_ucx.def`, `container/Dockerfile` | Arquivos gerados pelo HPCCM |
| `scripts/00_probe_login.sh`, `pbs/probe_compute.pbs` | Levantamento do ambiente (login e nó de computação) |
| `scripts/01_spack_setup.sh` | Clona o Spack v1.2.2 e concretiza o ambiente (nó de login) |
| `pbs/spack_install.pbs` | Compila o ambiente Spack num nó de computação |
| `scripts/02_build_container.sh` | Constrói a imagem `.sif` com `apptainer build --fakeroot` |
| `pbs/osu_bench.pbs` | Experimento: nativo e contêiner no mesmo job, 2 nós, 1 processo por nó |
| `pbs/pbs_tmrsh_shell.sh` | Launcher remoto do Hydra sobre o PBS TM (precisa de permissão de execução) |
| `scripts/03_summarize.py` | Consolida os logs em `summary.csv` e `ib_check.txt` |
| `scripts/04_plots.py` | Gera os gráficos de largura de banda e de latência |
| `results/run_1048013/` | Logs completos da execução usada no relatório |
| `results/run_1048012/` | Primeira submissão (falhou no lançamento remoto, ver relatório §3) |

## Como reproduzir

Todos os comandos rodam a partir deste diretório (`Atividade-1/`), no nó de login do Lovelace.

```bash
# 0. Ambiente comum e permissão de execução do launcher remoto
source env.sh
chmod +x pbs/pbs_tmrsh_shell.sh

# 1. Host: Spack v1.2.2 em $HOME, concretização (gera spack/spack.lock) e compilação via PBS
bash scripts/01_spack_setup.sh > results/spack_setup.log 2>&1
qsub pbs/spack_install.pbs                  # fila par16, ~15 min

# 2. Contêiner: gerar .def/Dockerfile com HPCCM e construir a imagem
python3 -m pip install --user hpccm         # se o hpccm ainda não estiver instalado
cd container
hpccm --recipe osu_mpich_ucx.py --format singularity --singularity-version=3.2 > osu_mpich_ucx.def
hpccm --recipe osu_mpich_ucx.py --format docker > Dockerfile
cd ..
bash scripts/02_build_container.sh 2>&1 | tee results/container_build.log

# 3. Experimento (2 nós da fila parexp; 5 repetições por padrão)
qsub pbs/osu_bench.pbs                      # ou: qsub -v REPS=3 pbs/osu_bench.pbs
#    -> results/run_<JOBID>/{native,container,check}/

# 4. Análise e gráficos
python3 scripts/03_summarize.py results/run_<JOBID>
python3 scripts/04_plots.py results/run_<JOBID> report/figures
```

Para usar a mesma especificação já concretizada, sem concretizar de novo, basta manter
o `spack/spack.lock` versionado e rodar só `qsub pbs/spack_install.pbs`, depois de
clonar o Spack v1.2.2 (primeiras linhas de `scripts/01_spack_setup.sh`).

## Observações

- **Launcher remoto.** O `pbs/pbs_tmrsh_shell.sh` é chamado diretamente pelo Hydra
  (`-launcher-exec`), então precisa de permissão de execução e de final de linha LF.
- **Aviso nos logs.** Os logs em `results/` têm a linha
  `UCX WARN unused environment variable: UCX_VERSION`. O aviso é inofensivo: na época o
  `env.sh` exportava a versão do UCX com esse nome, que o UCX trata como opção dele.
  A variável agora se chama `UCX_PKG_VERSION`.
