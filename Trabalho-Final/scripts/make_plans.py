#!/usr/bin/env python3
"""Gera os planos de experimentos em plans/ (um arquivo por job PBS).

Linha de plano:  tag  matriz  bloco  nós  procs_por_nó  threads  reps  [opções]
(ver pbs/run_plan.pbs). Todas as execuções usam o mesmo critério de parada
(tol 1e-8 no resíduo relativo, maxit 20000) e x0 = 0.

    python3 scripts/make_plans.py
    qsub -l select=1:ncpus=48:mpiprocs=48 -l walltime=00:50:00 -v PLAN=plans/node.txt  pbs/run_plan.pbs
    qsub -l select=1:ncpus=48:mpiprocs=48 -l walltime=00:40:00 -v PLAN=plans/opt.txt   pbs/run_plan.pbs
    qsub -l select=8:ncpus=48:mpiprocs=48 -l walltime=00:50:00 -v PLAN=plans/multi.txt pbs/run_plan.pbs
    qsub -q paralela -l select=4:ncpus=128:mpiprocs=128 -l walltime=00:50:00 -v PLAN=plans/multi128.txt pbs/run_plan.pbs
    qsub -q paralela -l select=4:ncpus=128:mpiprocs=128 -l walltime=00:45:00 -v PLAN=plans/multi128rc.txt pbs/run_plan.pbs
"""
from pathlib import Path

PLANS = Path(__file__).resolve().parent.parent / "plans"

# matriz -> tamanho de bloco "natural" (3 graus de liberdade por nó nas
# matrizes de elasticidade; 1 nas escalares)
MATS = {
    "consph": 3,             # SuiteSparse Williams/consph, n=83k, 72 nnz/linha
    "boneS01": 3,            # SuiteSparse Oberwolfach/boneS01, n=127k, 53 nnz/linha
    "thermal2": 1,           # SuiteSparse Schmid/thermal2, n=1,2M, 7 nnz/linha
    "gen:elast3d:64": 3,     # gerada, n=786k, 21 nnz/linha
    "gen:poisson3d:128": 1,  # gerada, n=2,1M, 7 nnz/linha
}
BIG = {"gen:elast3d:96": 3}  # só na escalabilidade entre nós (n=2,65M, 55M nnz)
HYBRID = [(48, 1), (24, 2), (16, 3), (12, 4), (8, 6), (4, 12), (2, 24), (1, 48)]
CORES = [1, 2, 4, 8, 16, 24, 32, 48]
REPS = 3


def line(tag, m, b, nodes, ppn, th, reps=REPS, extra=""):
    return f"{tag:<8} {m:<18} {b:>2} {nodes:>2} {ppn:>2} {th:>2} {reps} {extra}".rstrip()


def write(name, header, lines):
    (PLANS / name).write_text(header + "\n".join(lines) + "\n", encoding="utf-8")
    print(f"plans/{name}: {sum(1 for l in lines if l and not l.startswith('#'))} configurações")


def node_plan():
    L = ["aff      gen:elast3d:16      3  1  8  1 1 spread --affinity --maxit 50 --tol 1e-3",
         "aff      gen:elast3d:16      3  1  8  6 1 --affinity --maxit 50 --tol 1e-3",
         "# varredura de núcleos, MPI puro, processos espalhados pelos domínios NUMA"]
    for m, b in MATS.items():
        for c in CORES:
            L.append(line("cores", m, b, 1, c, 1, extra="spread"))
    L.append("# mesma varredura com processos compactos (preenchem um domínio NUMA por vez)")
    for m, b in MATS.items():
        for c in (6, 12, 24):
            L.append(line("compact", m, b, 1, c, 1))
    L.append("# combinações MPI x OpenMP no nó inteiro (48 núcleos)")
    for m, b in MATS.items():
        for p, t in HYBRID:
            L.append(line("hybrid", m, b, 1, p, t))
    write("node.txt", "# Um nó: escalabilidade forte em núcleos e MPI x OpenMP\n", L)


def opt_plan():
    L = ["# tamanho de bloco (48 processos MPI, kernel especializado, só blocos reais)"]
    blocks = {"consph": [1, 2, 3, 4, 6], "boneS01": [1, 2, 3, 6], "thermal2": [1, 2, 4],
              "gen:elast3d:64": [1, 2, 3, 6], "gen:poisson3d:128": [1, 2, 4, 8]}
    for m, bs in blocks.items():
        for b in bs:
            L.append(line("block", m, b, 1, 48, 1))
    L.append("# mesmo estudo com 8 processos x 6 threads")
    for m, bs in blocks.items():
        for b in bs:
            L.append(line("blockh", m, b, 1, 8, 6))
    L.append("# kernel do bloco: genérico (b em tempo de execução) e cblas_dgemv por bloco")
    for m in ("consph", "boneS01", "gen:elast3d:64"):
        for b in (3, 6):
            for k in ("generic", "blas"):
                L.append(line("kernel", m, b, 1, 48, 1, extra=f"--kernel {k}"))
    L.append("# variações em relação à configuração padrão (halo com sobreposição, partição")
    L.append("# por blocos, RCM, CG clássico, sem pré-condicionador, ELL só com blocos reais)")
    variants = [("ellfull", "--ell full"), ("norcm", "--reorder none"),
                ("allgath", "--comm allgather"), ("noovl", "--overlap 0"),
                ("rows", "--part rows"), ("single", "--cg single"), ("jacobi", "--prec jacobi"),
                ("ucxdef", "UCX_TLS=all")]
    for m, b in MATS.items():
        for tag, opt in variants:
            L.append(line(tag, m, b, 1, 48, 1, extra=opt))
        L.append(line("ucxdef", m, b, 1, 8, 6, extra="UCX_TLS=all"))
    write("opt.txt", "# Um nó: blocos, kernels e otimizações\n", L)


def multi_plan():
    L = ["aff      gen:elast3d:16      3  2  8  6 1 --affinity --maxit 50 --tol 1e-3",
         "# escalabilidade forte entre nós: 48x1, 8x6 e 1x48 por nó"]
    mats = dict(MATS, **BIG)
    for m, b in mats.items():
        for nodes in (1, 2, 4, 8):
            for p, t in ((48, 1), (8, 6), (1, 48)):
                L.append(line("nodes", m, b, nodes, p, t))
    L.append("# otimizações de comunicação com 4 e 8 nós (8 processos x 6 threads por nó)")
    variants = [("norcm", "--reorder none"), ("allgath", "--comm allgather"),
                ("noovl", "--overlap 0"), ("single", "--cg single"), ("rows", "--part rows"),
                ("ucxdef", "UCX_TLS=all")]
    for m, b in mats.items():
        L.append(line("ucxdef", m, b, 4, 48, 1, extra="UCX_TLS=all"))
        for nodes in (4, 8):
            for tag, opt in variants:
                L.append(line(tag, m, b, nodes, 8, 6, extra=opt))
    write("multi.txt", "# Até 8 nós: escalabilidade forte e comunicação\n", L)


def multi128_plan():
    """Fila paralela: nós de 128 núcleos (2 x 64), até 4 nós (512 núcleos)."""
    L = ["aff      gen:elast3d:16      3  2 16  8 1 --affinity --maxit 50 --tol 1e-3",
         "# escalabilidade forte entre nós: 128x1, 16x8 e 2x64 por nó"]
    mats = dict(MATS, **BIG)
    for m, b in mats.items():
        for nodes in (1, 2, 4):
            for p, t in ((128, 1), (16, 8), (2, 64)):
                L.append(line("nodes", m, b, nodes, p, t))
    L.append("# otimizações de comunicação com 4 nós (16 processos x 8 threads por nó)")
    variants = [("norcm", "--reorder none"), ("allgath", "--comm allgather"),
                ("noovl", "--overlap 0"), ("single", "--cg single"), ("ucxdef", "UCX_TLS=all")]
    for m, b in mats.items():
        L.append(line("ucxdef", m, b, 4, 128, 1, extra="UCX_TLS=all"))
        for tag, opt in variants:
            L.append(line(tag, m, b, 4, 16, 8, extra=opt))
    write("multi128.txt", "# Fila paralela (nós de 128 núcleos): até 4 nós\n", L)


RC_ENV = "UCX_TLS=self,sm,rc_x UCX_MAX_RNDV_LANES=1 UCX_CMA_BW=100000MBs"


def multi128rc_plan(env=RC_ENV):
    """Repetição da escalabilidade entre nós (fila paralela) com RC entre nós
    (menor latência que UD com muitos processos) e uma única via de rendezvous,
    o CMA, dentro do nó (o UCX não divide mais as mensagens intra-nó com a placa
    InfiniBand). Ver results/mpibench3_*.txt."""
    L = [f"# escalabilidade forte entre nós com {env}"]
    mats = dict(MATS, **BIG)
    for m, b in mats.items():
        for nodes in (1, 2, 4):
            for p, t in ((128, 1), (16, 8), (2, 64)):
                L.append(line("nodesrc", m, b, nodes, p, t, extra=env))
    write("multi128rc.txt", "# Fila paralela: escalabilidade com RC entre nós\n", L)


if __name__ == "__main__":
    node_plan()
    opt_plan()
    multi_plan()
    multi128_plan()
    multi128rc_plan()
