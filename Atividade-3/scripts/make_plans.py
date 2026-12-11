#!/usr/bin/env python3
"""
Gera os planos de experimento (plans/*.txt) executados por scripts/run_plan.sh.

Formato de cada linha:   tag  executável(cpu|cuda)  bind  argumentos do programa
  bind = close | spread | -   (OMP_PROC_BIND; com close/spread, OMP_PLACES=cores)

Planos:
  plans/cpu.txt         sequencial, banda de memória, OpenMP (3 variantes, threads,
                        afinidade) - 1 nó da fila parexp (48 núcleos)
  plans/gpu_tuning.txt  banda da GPU, varredura do bloco CUDA e de cy (N = 8192)
  plans/gpu_sizes.txt   7 variantes CUDA x 6 tamanhos, memória fixada x paginável

Todas as execuções usam ITERS iterações; a validação (-c full) compara cada
resultado, ponto a ponto, com a referência sequencial.
    python scripts/make_plans.py
"""
from pathlib import Path

ITERS = 1000
SIZES = (512, 1024, 2048, 4096, 8192, 16384)
THREADS = (1, 2, 4, 8, 12, 16, 24, 32, 40, 48)
BLOCKS = ((32, 1), (32, 2), (32, 4), (32, 8), (32, 16), (32, 32), (64, 2), (64, 4),
          (64, 8), (128, 1), (128, 2), (128, 4), (256, 1), (256, 2), (16, 16), (16, 8),
          (8, 8))
CUDA_VARIANTS = ("naive", "shared", "shared_rt", "coarse", "fused2", "fused2_rt", "graph")


def est_seconds(n, threads):
    """Estimativa grosseira do tempo de 1 repetição (~2 GLUP/s por thread,
    saturando em ~25 GLUP/s quando a malha não cabe em cache)."""
    rate = min(2.0 * threads, 25.0) if n >= 4096 else 4.0 * threads
    return (n - 2) ** 2 * ITERS / (rate * 1e9)


def reps_for(n, threads):
    t = est_seconds(n, threads)
    if t > 60:
        return "-r 1 -w 0"
    if t > 10:
        return "-r 3 -w 0"
    if t > 2:
        return "-r 3"
    return "-r 5"


def cpu(tag, bind, args):
    return f"{tag:9} cpu  {bind:6} {args}"


def cuda(tag, args):
    return f"{tag:9} cuda -      {args}"


plans = {"cpu": [], "gpu_tuning": [], "gpu_sizes": []}
c, gt, gs = plans["cpu"], plans["gpu_tuning"], plans["gpu_sizes"]

# ---- CPU --------------------------------------------------------------------------
c.append("# versão sequencial (referência do speedup e da validação)")
for n in SIZES:
    c.append(cpu("seq", "-", f"-v seq -n {n} -i {ITERS} {reps_for(n, 1)}"))

c.append("# banda de memória (cópia, first touch), N=8192: 2 x 256 MiB")
for bind in ("spread", "close"):
    for t in (1, 2, 4, 8, 12, 16, 24, 32, 40, 48):
        c.append(cpu("bw", bind, f"-v copy -n 8192 -i 20 -t {t} -r 5"))

c.append("# escalabilidade OpenMP (variante region, threads espalhadas)")
for n in SIZES:
    for t in THREADS:
        if n == 16384 and t < 8:
            continue
        c.append(cpu("scal", "spread", f"-v omp -k region -n {n} -i {ITERS} -t {t} "
                                         f"{reps_for(n, t)}"))

c.append("# afinidade: threads compactas (close) x espalhadas (spread)")
for n in (2048, 8192):
    for t in THREADS:
        c.append(cpu("bind", "close", f"-v omp -k region -n {n} -i {ITERS} -t {t} "
                                       f"{reps_for(n, t)}"))

c.append("# variantes OpenMP: naive -> firsttouch -> region")
for k in ("naive", "firsttouch"):
    for n in SIZES:
        c.append(cpu("variant", "spread", f"-v omp -k {k} -n {n} -i {ITERS} -t 48 "
                                           f"{reps_for(n, 48)}"))
    for n in (512, 8192):
        for t in THREADS:
            if t == 48:
                continue
            c.append(cpu("variant", "spread", f"-v omp -k {k} -n {n} -i {ITERS} -t {t} "
                                               f"{reps_for(n, t)}"))

# ---- GPU: ajuste ------------------------------------------------------------------
gt.append("# banda da GPU (cudaMemcpy dispositivo -> dispositivo)")
for n in SIZES[1:]:
    gt.append(cuda("bw", f"-v bw -n {n} -i 200 -r 5"))
gt.append("# tamanho do bloco (N = 8192)")
for k in ("naive", "shared", "coarse", "fused2"):
    for bx, by in BLOCKS:
        gt.append(cuda("block", f"-v cuda -k {k} -n 8192 -i {ITERS} --bx {bx} --by {by} -r 3"))
gt.append("# linhas por thread na variante coarse (bloco 32 x 8)")
for cy in (1, 2, 4, 16, 32, 64):
    gt.append(cuda("cy", f"-v cuda -k coarse -n 8192 -i {ITERS} --cy {cy} -r 3"))

# ---- GPU: tamanhos ----------------------------------------------------------------
gs.append("# variantes x tamanhos (bloco 32 x 8, memória do host fixada)")
gs.append("# _rt: bloco definido em tempo de execução (sem templates)")
for n in SIZES:
    for k in CUDA_VARIANTS:
        gs.append(cuda("size", f"-v cuda -k {k} -n {n} -i {ITERS} -r {3 if n >= 16384 else 5}"))
gs.append("# transferências com memória paginável (comparar com a fixada acima)")
for n in SIZES:
    gs.append(cuda("pageable", f"-v cuda -k naive -n {n} -i {ITERS} --pageable "
                               f"-r {3 if n >= 16384 else 5}"))

outdir = Path(__file__).resolve().parent.parent / "plans"
outdir.mkdir(exist_ok=True)
header = "# tag  executável  bind  argumentos\n"
for name, lines in plans.items():
    (outdir / f"{name}.txt").write_text(header + "\n".join(lines) + "\n", encoding="utf-8",
                                        newline="\n")
    print(f"plans/{name}.txt: {sum(1 for l in lines if not l.startswith('#'))} execuções")
