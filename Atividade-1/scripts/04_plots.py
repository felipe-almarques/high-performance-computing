#!/usr/bin/env python3
"""
Passo 4: gráficos nativo x contêiner a partir dos logs do osu_bench.pbs.

Para cada teste (osu_bw e osu_latency) gera uma figura com dois painéis que
compartilham o eixo x (tamanho da mensagem, escala log2):
  - superior: média das repetições (linha + marcador), barras de erro de
    ±1 desvio-padrão e cada repetição individual (pontos claros);
  - inferior: razão contêiner/nativo das médias (1 = desempenho idêntico).

    python scripts/04_plots.py results/run_1048013 report/figures
"""
import re
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

run, outdir = Path(sys.argv[1]), Path(sys.argv[2])
outdir.mkdir(parents=True, exist_ok=True)

# ---- Leitura dos logs -------------------------------------------------------
data = defaultdict(lambda: defaultdict(list))  # (teste, cenário) -> tamanho -> valores
for sc in ("native", "container"):
    for log in sorted((run / sc).glob("osu_*_rep*.log")):
        test = re.match(r"osu_(\w+?)_rep\d+", log.stem).group(1)
        for line in log.read_text(errors="replace").splitlines():
            m = re.fullmatch(r"\s*(\d+)\s+([\d.]+)\s*", line)
            if m:
                data[(test, sc)][int(m[1])].append(float(m[2]))

# ---- Estilo -----------------------------------------------------------------
# Paleta categórica validada (azul / laranja). O laranja tem contraste < 3:1 com
# o fundo branco, então a identidade também é dada por marcador e tracejado.
STYLE = {
    "native":    dict(color="#257de0", marker="o", ls="-",  label="Nativo (Spack)"),
    "container": dict(color="#f47230", marker="s", ls="--", label="Contêiner (Apptainer)"),
}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.titlesize": 8.5,
    "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.linewidth": 0.6,
    "pdf.fonttype": 42,
})


def size_label(b, _pos=None):
    for unit, k in (("MiB", 2**20), ("KiB", 2**10)):
        if b >= k:
            return f"{b // k:g} {unit}" if b % k == 0 else f"{b / k:g} {unit}"
    return f"{b:g} B"


def plot(test, ylabel, title, fname, ylog, legend_loc, ref=None):
    fig, (ax, axr) = plt.subplots(
        2, 1, sharex=True, figsize=(3.45, 3.7),
        gridspec_kw=dict(height_ratios=[3, 1.15], hspace=0.08))
    sizes = sorted(data[(test, "native")])
    means = {}
    for sc, s in STYLE.items():
        vals = [data[(test, sc)][x] for x in sizes]
        means[sc] = [st.mean(v) for v in vals]
        sd = [st.stdev(v) for v in vals]
        # repetições individuais (pontos claros, levemente deslocados em x)
        shift = 0.94 if sc == "native" else 1.06
        for x, v in zip(sizes, vals):
            ax.scatter([x * shift] * len(v), v, s=6, color=s["color"], alpha=0.35,
                       linewidths=0, zorder=2)
        ax.errorbar(sizes, means[sc], yerr=sd, color=s["color"], marker=s["marker"],
                    ls=s["ls"], lw=1.3, ms=3.6, mfc="white", mew=1.0,
                    capsize=2, elinewidth=0.8, label=s["label"], zorder=3)
    ax.set_xscale("log", base=2)
    if ylog:
        ax.set_yscale("log")
    if ref:
        ax.axhline(ref[0], color=TEXT2, lw=0.8, ls=":", zorder=1)
        ax.text(1, ref[0] * 1.15, ref[1], color=TEXT2, fontsize=6.5, va="bottom")
        ax.set_ylim(1, ref[0] * 2.6)
    ax.set_ylabel(ylabel)
    ax.set_title(title, color=TEXT, loc="left")
    ax.grid(True, which="major", color=GRID, lw=0.5)
    ax.legend(loc=legend_loc, frameon=False)
    for a in (ax, axr):
        a.spines[["top", "right"]].set_visible(False)

    ratio = [c / n for c, n in zip(means["container"], means["native"])]
    axr.axhline(1, color=TEXT2, lw=0.8)
    axr.plot(sizes, ratio, color=TEXT, marker="D", ms=2.8, lw=0.9)
    axr.set_ylabel("contêiner /\nnativo")
    axr.set_ylim(0.75, 2.1 if max(ratio) > 1.4 else 1.35)
    axr.grid(True, which="major", color=GRID, lw=0.5)
    axr.set_xlabel("Tamanho da mensagem (bytes, escala log)")
    ticks = [2**i for i in range(0, 23, 2)]
    axr.xaxis.set_major_locator(FixedLocator(ticks))
    axr.xaxis.set_minor_locator(NullLocator())
    axr.xaxis.set_major_formatter(FuncFormatter(size_label))
    plt.setp(axr.get_xticklabels(), rotation=45, ha="right")
    fig.savefig(outdir / fname, bbox_inches="tight")
    fig.savefig(outdir / fname.replace(".pdf", ".png"), dpi=200, bbox_inches="tight")
    print("gravado", outdir / fname)


plot("bw", "Largura de banda (MB/s)", "osu_bw: largura de banda unidirecional",
     "osu_bw.pdf", ylog=True, legend_loc="lower right", ref=(12500, "limite teórico: 100 Gb/s = 12 500 MB/s"))
plot("latency", "Latência (µs)", "osu_latency: latência (meia ida e volta)",
     "osu_latency.pdf", ylog=True, legend_loc="upper left")
