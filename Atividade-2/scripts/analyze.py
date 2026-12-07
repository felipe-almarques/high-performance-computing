#!/usr/bin/env python3
"""
Consolida os resultados dos planos de experimento e gera tabelas e gráficos.

Lê results/<plano>_<jobid>/{results,verify}.csv e grava:
  results/summary.csv         uma linha por configuração: mediana, mín., máx.,
                              média, desvio-padrão e CV das repetições; speedup e
                              eficiência (definições abaixo)
  results/verify_all.csv      todas as verificações de corretude
  report/figures/*.pdf|png    gráficos do relatório

Definições (T = mediana das repetições de uma configuração):
  speedup vs serial   S = T_serial(N) / T          (T_serial: versão serial, bloco B_SERIAL)
  speedup relativo    S_rel = T_versão(N, p=1) / T (mesma versão com 1 processo)
  eficiência          E = S_rel / núcleos          (núcleos = processos x threads)
  eficiência fraca    E_w = T(p=1) / T(p)          (trabalho por processo constante)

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
KEY = ["tag", "version", "n", "block", "procs", "nodes", "ppn", "threads"]

# Blocos escolhidos a partir do plano blocks (os mesmos de scripts/make_plans.py)
B_SERIAL, B_MPI, B_BLAS = 256, 128, 256


# ---------------------------------------------------------------------------------
# Leitura e agregação
# ---------------------------------------------------------------------------------
def layout(raw):
    """(nós, procs/nó) de cada linha RESULT, tirados da linha '###' que o driver
    (pbs/run_plan.pbs) escreve antes de cada configuração. Os campos nodes/ppn que o
    programa imprimia nos primeiros jobs vinham de MPI_COMM_TYPE_SHARED, que nesse
    MPICH devolve um comunicador por processo (ver src/grid.c)."""
    cur, out = None, []
    for line in raw.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("### ") and " nodes=" in line:
            kv = dict(t.split("=", 1) for t in line.split() if "=" in t)
            cur = (int(kv["nodes"]), int(kv["ppn"]))
        elif line.startswith("RESULT,"):
            out.append(cur)
    return out


def load():
    res, ver = [], []
    for d in sorted(p for p in RES.iterdir() if p.is_dir() and (p / "results.csv").exists()):
        df = pd.read_csv(d / "results.csv")
        lay = layout(d / "raw.log")
        assert len(lay) == len(df), d
        df["nodes"], df["ppn"] = [x[0] for x in lay], [x[1] for x in lay]
        df["run"] = d.name
        res.append(df)
        v = pd.read_csv(d / "verify.csv")
        v["run"] = d.name
        ver.append(v)
    df, ver = pd.concat(res, ignore_index=True), pd.concat(ver, ignore_index=True)
    # Se uma configuração foi repetida em outro job, fica a execução mais recente
    last = df.groupby(KEY)["run"].transform("max")
    return df[df["run"] == last].copy(), ver


def summarize(df):
    g = df.groupby(KEY)
    s = g["time_s"].agg(t_med="median", t_min="min", t_max="max", t_mean="mean",
                        t_std="std", reps="count").reset_index()
    for col in ("comp_max_s", "comm_max_s", "comp_avg_s", "comm_avg_s", "gflops"):
        s[col] = g[col].median().values
    s["cv_pct"] = 100 * s["t_std"] / s["t_mean"]
    s["cores"] = s["procs"] * s["threads"]
    s["comm_frac"] = s["comm_avg_s"] / (s["comm_avg_s"] + s["comp_avg_s"])

    # referência: execução serial do plano principal (tag serial, bloco B_SERIAL)
    serial = s[(s.tag == "serial") & (s.block == B_SERIAL)].set_index("n")["t_med"]
    s["speedup_serial"] = s["n"].map(serial) / s["t_med"]
    base = (s[(s.procs == 1) & (s.threads == 1) & s.tag.isin(["strong", "blocks"])]
            .sort_values("tag", ascending=False)  # prefere strong
            .drop_duplicates(["version", "n", "block"])
            .set_index(["version", "n", "block"])["t_med"])
    s["speedup_rel"] = [base.get((v, n, b), np.nan) / t
                        for v, n, b, t in zip(s.version, s.n, s.block, s.t_med)]
    s["eff_rel"] = s["speedup_rel"] / s["cores"]
    return s


# ---------------------------------------------------------------------------------
# Estilo (paleta categórica validada; identidade também por marcador/tracejado)
# ---------------------------------------------------------------------------------
C1, C2, C3 = "#257de0", "#f47230", "#00b894"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
COLOR_N = {2000: C1, 4000: C2, 6000: C3}
MARK_N = {2000: "o", 4000: "s", 6000: "^"}
LS_V = {"mpi": "--", "blas": "-", "serial": ":"}
NAME_V = {"serial": "Serial", "mpi": "MPI", "blas": "MPI+OpenBLAS"}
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


def log2_axis(ax, ticks):
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(ScalarFormatter())


def errbar(ax, d, x, y="t_med", **kw):
    """Mediana com barras indo do mínimo ao máximo das repetições."""
    d = d.sort_values(x)
    if y == "t_med":
        lo, hi = d["t_min"], d["t_max"]
    else:  # taxa (p.ex. GFLOP/s) ~ 1/tempo: o menor tempo dá o maior valor
        lo, hi = d[y] * d["t_med"] / d["t_max"], d[y] * d["t_med"] / d["t_min"]
    yerr = [d[y] - lo, hi - d[y]]
    ax.errorbar(d[x], d[y], yerr=yerr, capsize=1.8, elinewidth=0.7, lw=1.2, ms=3.4,
                mfc="white", mew=0.9, **kw)


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("figura:", name)


# ---------------------------------------------------------------------------------
# Figuras
# ---------------------------------------------------------------------------------
def fig_blocks(s):
    b = s[s.tag == "blocks"]
    if b.empty:
        return
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    series = [("serial", 2000, 1, C1, "o", ":", "Serial, N=2000"),
              ("serial", 4000, 1, C1, "s", "-", "Serial, N=4000"),
              ("mpi", 4000, 48, C2, "s", "--", "MPI, 48 proc., N=4000"),
              ("blas", 4000, 48, C3, "^", "-", "MPI+OpenBLAS, 48 proc., N=4000"),
              ("blas", 4000, 1, C3, "D", ":", "MPI+OpenBLAS, 1 proc., N=4000")]
    for v, n, p, c, m, ls, lab in series:
        d = b[(b.version == v) & (b.n == n) & (b.procs == p)]
        if d.empty:
            continue
        errbar(ax, d, "block", "gflops", color=c, marker=m, ls=ls, label=lab)
    log2_axis(ax, sorted(b.block.unique()))
    ax.set_yscale("log")
    ax.set_xlabel("Tamanho do bloco $b$")
    ax.set_ylabel("Desempenho (GFLOP/s)")
    style(ax)
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
    save(fig, "blocks")


def fig_strong(s):
    st = s[s.tag.isin(["strong", "multi"]) & (s.threads == 1)]
    if st.empty:
        return
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.45), gridspec_kw=dict(wspace=0.42))
    ticks = [1, 2, 4, 8, 16, 48, 192]
    for v in ("mpi", "blas"):
        for n in (2000, 4000, 6000):
            d = st[(st.version == v) & (st.n == n)]
            if d.empty:
                continue
            kw = dict(color=COLOR_N[n], marker=MARK_N[n], ls=LS_V[v])
            errbar(axes[0], d, "cores", **kw, label=f"{NAME_V[v]}, N={n}")
            axes[1].plot(d.sort_values("cores").cores, d.sort_values("cores").eff_rel,
                         lw=1.2, ms=3.4, mfc="white", mew=0.9, **kw)
            if n == 6000:
                axes[2].plot(d.sort_values("cores").cores, 100 * d.sort_values("cores").comm_frac,
                             lw=1.2, ms=3.4, mfc="white", mew=0.9, color=C2 if v == "mpi" else C3,
                             marker="s" if v == "mpi" else "^", ls=LS_V[v], label=NAME_V[v])
    for ax in axes:
        log2_axis(ax, ticks)
        ax.set_xlabel("Núcleos (1 processo por núcleo)")
        ax.axvline(48, color=TEXT2, lw=0.6, ls=":")
        style(ax)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Tempo (s)")
    style(axes[0], "(a) tempo")
    axes[1].axhline(1, color=TEXT2, lw=0.7)
    axes[1].set_ylabel("Eficiência $E = T_1 / (p\\,T_p)$")
    axes[1].set_ylim(0, 1.15)
    style(axes[1], "(b) eficiência paralela")
    axes[2].set_ylabel("Comunicação (% do tempo)")
    axes[2].set_ylim(0, 100)
    style(axes[2], "(c) fração de comunicação, N=6000")
    axes[2].legend(frameon=False, loc="upper left")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    save(fig, "strong")


def fig_nodes_hybrid(s):
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.4), gridspec_kw=dict(wspace=0.3))
    # (a) mesmo número de processos em 1, 2 ou 4 nós (N = 6000)
    ax = axes[0]
    cfgs = [(48, 1, 48), (48, 2, 24), (48, 4, 12), (96, 2, 48), (96, 4, 24)]
    labels = [f"{p} proc.\n{nd}×{pp}" for p, nd, pp in cfgs]
    x = np.arange(len(cfgs))
    for i, (v, c) in enumerate((("mpi", C2), ("blas", C3))):
        t, lo, hi = [], [], []
        for p, nd, pp in cfgs:
            d = s[(s.version == v) & (s.n == 6000) & (s.procs == p) & (s.nodes == nd)
                  & (s.ppn == pp) & (s.threads == 1) & s.tag.isin(["strong", "nodes", "multi"])]
            r = d.iloc[0] if len(d) else None
            t.append(r.t_med if r is not None else np.nan)
            lo.append(r.t_med - r.t_min if r is not None else 0)
            hi.append(r.t_max - r.t_med if r is not None else 0)
        ax.bar(x + (i - 0.5) * 0.38, t, 0.36, yerr=[lo, hi], color=c, capsize=1.5,
               error_kw=dict(elinewidth=0.7, ecolor=TEXT), label=NAME_V[v],
               edgecolor="white", lw=0.6)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Tempo (s), N=6000")
    ax.set_xlabel("Processos e distribuição (nós × proc./nó)")
    style(ax, "(a) mesmos processos em mais nós")
    ax.legend(frameon=False)
    # (b) híbrido: processos x threads = 48 núcleos
    ax = axes[1]
    h = s[s.tag == "hybrid"]
    for n in (4000, 6000):
        d = h[h.n == n].sort_values("procs")
        if d.empty:
            continue
        errbar(ax, d, "procs", color=COLOR_N[n], marker=MARK_N[n], ls="-", label=f"N={n}")
    log2_axis(ax, [1, 2, 4, 6, 12, 24, 48])
    ax.set_xticks([1, 2, 4, 6, 8, 12, 16, 24, 48])
    ax.set_xticklabels([f"{p}×{48 // p}" for p in [1, 2, 4, 6, 8, 12, 16, 24, 48]], rotation=45)
    ax.set_xlabel("Processos MPI × threads OpenBLAS (48 núcleos)")
    ax.set_ylabel("Tempo (s)")
    # Um valor atípico (2x24, N=6000) passa do eixo: o máximo é escrito ao lado
    ymax = 0.35
    ax.set_ylim(0, ymax)
    for _, r in h[h.t_max > ymax].iterrows():
        ax.annotate(f"máx. {r.t_max:.2f} s", (r.procs, ymax), xytext=(4, -8),
                    textcoords="offset points", fontsize=6, color=TEXT2)
    style(ax, "(b) MPI+OpenBLAS híbrido, 1 nó")
    ax.legend(frameon=False)
    save(fig, "nodes_hybrid")


def fig_weak(s):
    w = s[s.tag == "weak"]
    if w.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.3), gridspec_kw=dict(wspace=0.3))
    for v, c, m in (("mpi", C2, "s"), ("blas", C3, "^")):
        d = w[w.version == v].sort_values("procs")
        if d.empty:
            continue
        t1 = d[d.procs == 1].t_med.iloc[0]
        errbar(axes[0], d, "procs", color=c, marker=m, ls=LS_V[v],
               label=f"{NAME_V[v]} (N={d.n.min()}→{d.n.max()})")
        axes[1].plot(d.procs, t1 / d.t_med, color=c, marker=m, ls=LS_V[v], lw=1.2, ms=3.4,
                     mfc="white", mew=0.9, label=NAME_V[v])
    for ax in axes:
        log2_axis(ax, [1, 2, 4, 8, 16, 48, 96, 192])
        ax.set_xlabel("Processos ($N = N_0\\,p^{1/3}$)")
        ax.axvline(48, color=TEXT2, lw=0.6, ls=":")
    axes[0].set_ylabel("Tempo (s)")
    axes[0].set_ylim(bottom=0)
    style(axes[0], "(a) tempo")
    axes[0].legend(frameon=False, loc="lower right")
    axes[1].axhline(1, color=TEXT2, lw=0.7)
    axes[1].set_ylim(0, 1.15)
    axes[1].set_ylabel("Eficiência fraca $T_1/T_p$")
    style(axes[1], "(b) eficiência fraca")
    save(fig, "weak")


def main():
    df, ver = load()
    s = summarize(df)
    s.to_csv(RES / "summary.csv", index=False, float_format="%.6g")
    ver.to_csv(RES / "verify_all.csv", index=False)
    print(f"{len(df)} medições, {len(s)} configurações, {len(ver)} verificações "
          f"({(ver.status == 'OK').sum()} OK)")
    fig_blocks(s)
    if (s.tag == "strong").any():
        fig_strong(s)
        fig_nodes_hybrid(s)
        fig_weak(s)


if __name__ == "__main__":
    main()
