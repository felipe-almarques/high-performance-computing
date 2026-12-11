#!/usr/bin/env python3
"""
Gera os planos de experimento (plans/*.txt) executados por pbs/run_plan.pbs.

Formato de cada linha:
    tag  versão  N  bloco  nós  procs_por_nó  threads_blas  repetições  verificação

Experimentos (tags):
  strong   escalabilidade forte em 1 nó: N fixo, p = 1..48 processos (1 por núcleo)
  serial   versão serial (referência do speedup)
  blocks   influência do tamanho do bloco
  hybrid   MPI + OpenBLAS em 1 nó: processos x threads = 48 núcleos
  nodes    mesmo total de processos distribuído em 1, 2 ou 4 nós
  multi    escalabilidade forte em 2-4 nós (96-192 processos)
  weak     escalabilidade fraca: N = N0 * p^(1/3) (trabalho 2N^3/p constante)

Planos (um job PBS por plano):
  plans/blocks.txt     varredura do tamanho do bloco (1 nó) - rodado primeiro
  plans/1node.txt      serial, forte, híbrido e fraca em 1 nó
  plans/multinode.txt  2 a 4 nós
Os blocos usados nos planos de escalabilidade são escolhidos a partir de blocks:
    python scripts/make_plans.py --b-serial 256 --b-mpi 128 --b-blas 256
"""
import argparse
from pathlib import Path

SIZES = (2000, 4000, 6000)
P_1NODE = (1, 2, 4, 8, 16, 24, 32, 48)          # processos em 1 nó (48 núcleos)
CORES = 48                                      # núcleos por nó na fila parexp
REPS = 10       # execuções paralelas curtas: mais repetições
REPS_LONG = 5   # serial e 1 processo com N >= 4000 (cada repetição leva segundos)

ap = argparse.ArgumentParser()
ap.add_argument("--b-serial", type=int, default=256)
ap.add_argument("--b-mpi", type=int, default=128)
ap.add_argument("--b-blas", type=int, default=256)
args = ap.parse_args()
B_SERIAL, B_MPI, B_BLAS = args.b_serial, args.b_mpi, args.b_blas


def verify_for(n):
    """Verificação completa (dgemm no processo 0) até 6000; acima, Freivalds."""
    return "full" if n <= 6000 else "freivalds"


def line(tag, version, n, block, nodes, ppn, threads=1, reps=REPS):
    return f"{tag:7} {version:6} {n:6d} {block:5d} {nodes:2d} {ppn:3d} {threads:3d} {reps:2d} {verify_for(n)}"


def weak_n(n0, p):
    """N com 2N^3/p constante, arredondado para múltiplo de 8."""
    return int(round(n0 * p ** (1 / 3) / 8) * 8)


plans = {"blocks": [], "1node": [], "multinode": []}
blocks, one, multi = plans["blocks"], plans["1node"], plans["multinode"]

# ---- 1 nó -------------------------------------------------------------------------
one.append("# versão serial (referência do speedup)")
for n in SIZES:
    one.append(line("serial", "serial", n, B_SERIAL, 1, 1, reps=REPS_LONG))

one.append("# escalabilidade forte em 1 nó")
for version, b in (("mpi", B_MPI), ("blas", B_BLAS)):
    for n in SIZES:
        for p in P_1NODE:
            one.append(line("strong", version, n, b, 1, p, reps=REPS_LONG if p == 1 else REPS))

blocks.append("# tamanho do bloco: serial (N=2000, 4000), MPI e MPI+BLAS com 48 processos, BLAS com 1 processo")
for b in (8, 16, 32, 64, 128, 256, 512):
    blocks.append(line("blocks", "serial", 2000, b, 1, 1))
    blocks.append(line("blocks", "serial", 4000, b, 1, 1, reps=3))
for b in (16, 32, 64, 128, 256, 512, 1024):
    blocks.append(line("blocks", "mpi", 4000, b, 1, CORES))
    blocks.append(line("blocks", "blas", 4000, b, 1, CORES))
    blocks.append(line("blocks", "blas", 4000, b, 1, 1))

one.append("# híbrido: processos x threads do OpenBLAS = 48 núcleos")
for n in (4000, 6000):
    for ppn in (48, 24, 16, 12, 8, 6, 4, 2, 1):
        one.append(line("hybrid", "blas", n, B_BLAS, 1, ppn, threads=CORES // ppn))

one.append("# escalabilidade fraca (1 nó)")
for version, n0 in (("mpi", 3000), ("blas", 4000)):
    for p in (1, 2, 4, 8, 16, 32, 48):
        one.append(line("weak", version, weak_n(n0, p), B_MPI if version == "mpi" else B_BLAS, 1, p))

# ---- 2 a 4 nós --------------------------------------------------------------------
multi.append("# mesmo número de processos em mais nós (comparar com 1 nó x 48 do plano 1node)")
for version, b in (("mpi", B_MPI), ("blas", B_BLAS)):
    for n in SIZES:
        for nodes, ppn in ((2, 24), (4, 12), (4, 24)):
            multi.append(line("nodes", version, n, b, nodes, ppn))

multi.append("# escalabilidade forte em 2-4 nós (48 processos por nó)")
for version, b in (("mpi", B_MPI), ("blas", B_BLAS)):
    for n in SIZES:
        for nodes in (2, 3, 4):
            multi.append(line("multi", version, n, b, nodes, CORES))

multi.append("# escalabilidade fraca (2-4 nós)")
for version, n0 in (("mpi", 3000), ("blas", 4000)):
    for nodes in (2, 4):
        p = nodes * CORES
        multi.append(line("weak", version, weak_n(n0, p), B_MPI if version == "mpi" else B_BLAS, nodes, CORES))

outdir = Path(__file__).resolve().parent.parent / "plans"
outdir.mkdir(exist_ok=True)
header = "# tag  versão  N  bloco  nós  procs/nó  threads  reps  verificação\n"
for name, lines in plans.items():
    # newline="\n": LF também no Windows (o driver PBS lê os campos com `read`)
    (outdir / f"{name}.txt").write_text(header + "\n".join(lines) + "\n", encoding="utf-8",
                                        newline="\n")
    print(f"plans/{name}.txt: {sum(1 for l in lines if not l.startswith('#'))} configurações")
