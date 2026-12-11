#!/usr/bin/env python3
"""
Consolida os resultados (results/<plano>_<job>/{results,verify}.csv) e gera as
tabelas e os gráficos do relatório.

Saídas:
  results/summary.csv     uma linha por configuração: mediana, mín., máx., média,
                          desvio-padrão e CV das repetições; GLUP/s; speedups
  results/verify_all.csv  todas as validações (erro absoluto e relativo máximos)
  report/figures/*.pdf|png

Definições (T = mediana das repetições do laço de iterações):
  speedup vs sequencial       S = T_seq(N) / T
  speedup com transferências  S_tot = T_seq(N) / (T + T_H2D + T_D2H)   (GPU)
  eficiência OpenMP           E = T_region(N, 1 thread) / (p * T_p)
  GLUP/s = (N-2)^2 * iterações / T / 1e9;  banda efetiva = 8 B x GLUP/s

    python scripts/analyze.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES, FIG = ROOT / "results", ROOT / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
KEY = ["tag", "version", "variant", "n", "iters", "threads", "bind", "bx", "by", "cy",
       "pinned"]
SIZES = [512, 1024, 2048, 4096, 8192, 16384]


def load():
    res, ver = [], []
    for d in sorted(p for p in RES.iterdir() if p.is_dir() and (p / "results.csv").exists()):
        if d.name.startswith("calib"):
            continue
        df = pd.read_csv(d / "results.csv", keep_default_na=False)
        df["run"] = d.name
        res.append(df)
        v = pd.read_csv(d / "verify.csv", keep_default_na=False)
        v["run"] = d.name
        ver.append(v)
    df, ver = pd.concat(res, ignore_index=True), pd.concat(ver, ignore_index=True)
    last = df.groupby(KEY)["run"].transform("max")  # configuração repetida: a mais recente
    return df[df["run"] == last].copy(), ver


def summarize(df):
    g = df.groupby(KEY)
    s = g["time_s"].agg(t_med="median", t_min="min", t_max="max", t_mean="mean",
                        t_std="std", reps="count").reset_index()
    for col in ("glups", "gbs", "h2d_s", "d2h_s"):
        s[col] = g[col].median().values
    s["cv_pct"] = 100 * s["t_std"].fillna(0) / s["t_mean"]
    seq = s[s.version == "seq"].set_index("n")["t_med"]
    s["t_seq"] = s["n"].map(seq)
    s["speedup_seq"] = s["t_seq"] / s["t_med"]
    s["t_total"] = s["t_med"] + s["h2d_s"] + s["d2h_s"]
    s["speedup_seq_total"] = s["t_seq"] / s["t_total"]
    base = (s[(s.version == "omp") & (s.threads == 1)]
            .drop_duplicates(["variant", "n", "bind"]).set_index(["variant", "n", "bind"])["t_med"])
    s["eff_omp"] = [base.get((k, n, b), np.nan) / (p * t) if v == "omp" else np.nan
                    for v, k, n, b, p, t in zip(s.version, s.variant, s.n, s.bind, s.threads,
                                                 s.t_med)]
    return s


# ---------------------------------------------------------------------------------
# Estilo: paleta categórica validada (skill dataviz); identidade também por
# marcador e tracejado, pois o laranja tem contraste < 3:1 com o fundo branco.
# ---------------------------------------------------------------------------------
PAL = ["#257de0", "#f47230", "#00b894", "#8e44ad", "#c0392b", "#5d6d7e"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
MARK = ["o", "s", "^", "D", "v", "P"]
LS = ["-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1))]
plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.8,
    "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.linewidth": 0.6, "pdf.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False,
})


def style(ax, title=None):
    ax.grid(True, which="major", color=GRID, lw=0.5)
    if title:
        ax.set_title(title, loc="left", color=TEXT)


def log2_axis(ax, ticks, axis="x"):
    a = ax.xaxis if axis == "x" else ax.yaxis
    (ax.set_xscale if axis == "x" else ax.set_yscale)("log", base=2)
    a.set_major_locator(FixedLocator(ticks))
    a.set_minor_locator(NullLocator())
    a.set_major_formatter(ScalarFormatter())


def line(ax, d, x, y, i, label=None, rate=True):
    """Mediana com barras do mínimo ao máximo das repetições."""
    d = d.sort_values(x)
    if rate:  # taxa ~ 1/tempo: o menor tempo dá a maior taxa
        lo, hi = d[y] * d.t_med / d.t_max, d[y] * d.t_med / d.t_min
    else:
        lo, hi = d.t_min, d.t_max
    ax.errorbar(d[x], d[y], yerr=[d[y] - lo, hi - d[y]], color=PAL[i], marker=MARK[i],
                ls=LS[i], lw=1.2, ms=3.4, mfc="white", mew=0.9, capsize=1.6,
                elinewidth=0.6, label=label)


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("figura:", name)


# ---------------------------------------------------------------------------------
# Figuras
# ---------------------------------------------------------------------------------
def fig_omp(s):
    """(a) GLUP/s x threads por N com o limite da banda; (b) eficiência; (c) afinidade."""
    sc = s[(s.version == "omp") & (s.variant == "region") & (s.bind == "spread")]
    bw = s[(s.version == "copy") & (s.bind == "spread")].sort_values("threads")
    if sc.empty:
        return
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.0), gridspec_kw=dict(wspace=0.38))
    ticks = [1, 2, 4, 8, 16, 32, 48]
    for i, n in enumerate(SIZES):
        d = sc[sc.n == n]
        if d.empty:
            continue
        line(axes[0], d, "threads", "glups", i, f"N={n}")
        dd = d.sort_values("threads")
        axes[1].plot(dd.threads, dd.eff_omp, color=PAL[i], marker=MARK[i], ls=LS[i], lw=1.2,
                     ms=3.4, mfc="white", mew=0.9)
    if not bw.empty:
        axes[0].plot(bw.threads, bw.glups, color=TEXT, lw=1.6, ls=(0, (1, 1.5)),
                     label="banda de cópia (8 B/ponto)")
    axes[0].set_yscale("log")
    axes[0].set_ylabel("GLUP/s")
    style(axes[0], "(a) desempenho")
    axes[1].axhline(1, color=TEXT2, lw=0.7)
    axes[1].set_ylabel("Eficiência $T_1/(p\\,T_p)$")
    axes[1].set_ylim(bottom=0)
    style(axes[1], "(b) eficiência")
    # (c) close x spread
    for i, n in ((2, 2048), (4, 8192)):
        for bind, ls, mk in (("spread", "-", MARK[i]), ("close", "--", "x")):
            d = s[(s.version == "omp") & (s.variant == "region") & (s.n == n) &
                  (s.bind == bind)].sort_values("threads")
            if d.empty:
                continue
            axes[2].plot(d.threads, d.glups, color=PAL[i], ls=ls, marker=mk, lw=1.2, ms=3.6,
                         mfc="white", mew=0.9, label=f"N={n}, {bind}")
    axes[2].set_ylabel("GLUP/s")
    style(axes[2], "(c) afinidade das threads")
    axes[2].legend(frameon=False, loc="upper left")
    for ax in axes:
        log2_axis(ax, ticks)
        ax.set_xlabel("Threads OpenMP")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=7, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.98),
               columnspacing=1.2, handlelength=2.2)
    save(fig, "omp_scaling")


def fig_omp_variants(s):
    v = s[(s.version == "omp") & (s.bind == "spread") & (s.tag != "bind")]
    if v.empty:
        return
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 1.85), gridspec_kw=dict(wspace=0.38))
    names = (("naive", "naive"), ("firsttouch", "first touch"), ("region", "região única"))
    for ax, n in ((axes[0], 8192), (axes[1], 512)):
        for i, (k, lab) in enumerate(names):
            d = v[(v.variant == k) & (v.n == n)]
            if not d.empty:
                line(ax, d, "threads", "glups", i, lab)
        log2_axis(ax, [1, 2, 4, 8, 16, 32, 48])
        ax.set_xlabel("Threads OpenMP")
        ax.set_ylabel("GLUP/s")
        style(ax, f"({'a' if n == 8192 else 'b'}) N={n}")
    axes[0].legend(frameon=False, loc="upper left")
    ax = axes[2]
    w = 0.26
    x = np.arange(len(SIZES))
    for i, (k, lab) in enumerate(names):
        d = v[(v.variant == k) & (v.threads == 48)].set_index("n").reindex(SIZES)
        ax.bar(x + (i - 1) * w, d.glups, w * 0.95, color=PAL[i], label=lab, edgecolor="white",
               lw=0.4)
    ax.set_xticks(x, [str(n) for n in SIZES], rotation=30)
    ax.set_yscale("log")
    ax.set_ylim(bottom=5)
    ax.set_xlabel("N")
    ax.set_ylabel("GLUP/s")
    style(ax, "(c) 48 threads")
    save(fig, "omp_variants")


def fig_gpu_blocks(s):
    b = s[(s.tag == "block")]
    if b.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.1), gridspec_kw=dict(wspace=0.25,
                                                                         width_ratios=[2.3, 1]))
    cfg = (b[["bx", "by"]].drop_duplicates().assign(t=lambda d: d.bx * d.by)
           .sort_values(["t", "bx"]))
    labels = [f"{x}×{y}" for x, y in zip(cfg.bx, cfg.by)]
    pos = {(x, y): k for k, (x, y) in enumerate(zip(cfg.bx, cfg.by))}
    ax = axes[0]
    for i, k in enumerate(("naive", "shared", "coarse", "fused2")):
        d = b[b.variant == k].copy()
        d["x"] = [pos[(x, y)] for x, y in zip(d.bx, d.by)]
        line(ax, d, "x", "glups", i, k)
    bw = s[(s.version == "bw") & (s.n == 8192)]
    if not bw.empty:
        ax.axhline(bw.glups.iloc[0], color=TEXT, ls=(0, (1, 1.5)), lw=1.2,
                   label="banda (cudaMemcpy)")
    # separadores entre grupos com o mesmo número de threads por bloco
    tcount = list(cfg.t)
    for k in range(1, len(tcount)):
        if tcount[k] != tcount[k - 1]:
            ax.axvline(k - 0.5, color=GRID, lw=0.9)
    for t in sorted(set(tcount)):
        ks = [k for k, x in enumerate(tcount) if x == t]
        ax.text((ks[0] + ks[-1]) / 2, 4, f"{t} thr.", ha="center", fontsize=5.8, color=TEXT2)
    ax.set_xticks(range(len(labels)), labels, rotation=55)
    ax.set_xlabel("Bloco (bx × by), ordenado pelo nº de threads")
    ax.set_ylabel("GLUP/s (N=8192)")
    ax.set_ylim(0, 105)
    style(ax, "(a) tamanho do bloco")
    ax.grid(False, axis="x")
    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 0.08))
    ax = axes[1]
    c = s[(s.variant == "coarse") & (s.n == 8192) & (s.bx == 32) & (s.by == 8) &
          s.tag.isin(["cy", "block"])]
    if not c.empty:
        line(ax, c.drop_duplicates("cy"), "cy", "glups", 2)
        log2_axis(ax, sorted(c.cy.unique()))
    ax.set_xlabel("Linhas por thread (cy), bloco 32×8")
    ax.set_ylabel("GLUP/s (N=8192)")
    style(ax, "(b) variante coarse")
    save(fig, "gpu_blocks")


def fig_sizes(s):
    z = s[s.tag.isin(["size", "scal", "seq"])]
    if z.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.0), gridspec_kw=dict(wspace=0.28))
    ax = axes[0]
    series = [("seq", None, "Sequencial"), ("omp", "region", "OpenMP, 48 threads")] + \
             [("cuda", k, f"CUDA {k}") for k in ("naive", "shared", "coarse", "fused2", "graph")]
    cols = [5, 0, 1, 2, 3, 4, 1]  # graph = kernel naive: mesma cor, outro traço
    marks = ["P", "o", "s", "^", "D", "v", "x"]
    lss = [":", "-", "--", "-.", "-", (0, (5, 1)), ":"]
    for (ver, k, lab), c, m, ls in zip(series, cols, marks, lss):
        d = z[(z.version == ver)]
        if k:
            d = d[d.variant == k]
        if ver == "omp":
            d = d[(d.threads == 48) & (d.bind == "spread") & (d.tag == "scal")]
        if ver == "cuda":
            d = d[(d.tag == "size") & (d.pinned == 1)]
        d = d.sort_values("n")
        if d.empty:
            continue
        ax.plot(d.n, d.glups, color=PAL[c], marker=m, ls=ls, lw=1.2, ms=3.6, mfc="white",
                mew=0.9, label=lab)
    log2_axis(ax, SIZES)
    ax.set_yscale("log")
    ax.set_xlabel("N")
    ax.set_ylabel("GLUP/s (só iterações)")
    style(ax, "(a) desempenho por tamanho")
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, ncol=7, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.97),
               columnspacing=1.0, handlelength=2.0)
    # (b) fração do tempo total da GPU gasta nas cópias host<->GPU (naive)
    ax = axes[1]
    x = np.arange(len(SIZES))
    w = 0.38
    for i, (pin, lab) in enumerate(((1, "memória fixada"), (0, "memória paginável"))):
        d = s[(s.version == "cuda") & (s.variant == "naive") & (s.pinned == pin) &
              s.tag.isin(["size", "pageable"])].set_index("n").reindex(SIZES)
        tot = d.t_med + d.h2d_s + d.d2h_s
        ax.bar(x + (i - 0.5) * w, 100 * (d.h2d_s + d.d2h_s) / tot, w * 0.92, color=PAL[i],
               edgecolor="white", lw=0.4, label=lab)
    ax.set_xticks(x, [str(n) for n in SIZES])
    ax.set_xlabel("N")
    ax.set_ylabel("% do tempo total")
    ax.set_ylim(0, 14.5)
    ax.set_yticks(range(0, 14, 2))
    style(ax, "(b) cópias host↔GPU (naive, 1000 it.)")
    ax.legend(frameon=False, loc="upper left", ncol=2)
    save(fig, "sizes")


def main():
    df, ver = load()
    s = summarize(df)
    s.to_csv(RES / "summary.csv", index=False, float_format="%.6g")
    ver.to_csv(RES / "verify_all.csv", index=False)
    print(f"{len(df)} medições, {len(s)} configurações, {len(ver)} validações "
          f"({(ver.status == 'OK').sum()} OK)")
    fig_omp(s)
    fig_omp_variants(s)
    fig_gpu_blocks(s)
    fig_sizes(s)


if __name__ == "__main__":
    main()
