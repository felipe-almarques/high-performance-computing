#!/usr/bin/env python3
"""
Consolida os resultados (results/<plano>_<job>/raw.log) e gera as tabelas e os
gráficos do relatório.

Saídas:
  results/summary.csv    uma linha por configuração executada: mediana, mín. e máx.
                         do tempo de solução e do tempo por iteração (repetições),
                         decomposição do tempo (máximo entre processos), dados da
                         montagem (SETUP) e da validação (VERIFY)
  results/verify_all.csv todas as validações
  report/figures/*.pdf|png e report/tables/*.tex

Definições (T = mediana das repetições):
  speedup S = T_ref / T, eficiência E = S * p_ref / p, em que p = núcleos usados;
  a referência de cada curva está indicada no gráfico e no relatório.
  Como o número de iterações varia ligeiramente com a ordem das somas das
  reduções (até ~0,3% na matriz mais mal condicionada), comparamos o tempo
  POR ITERAÇÃO (t_iter); o tempo total e as iterações estão no summary.csv.

    python scripts/analyze.py
"""
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES, FIG, TAB = ROOT / "results", ROOT / "report" / "figures", ROOT / "report" / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

MATS = ["consph", "boneS01", "thermal2", "elast3d-64", "poisson3d-128", "elast3d-96"]
NAT_B = {"consph": 3, "boneS01": 3, "thermal2": 1, "elast3d-64": 3, "poisson3d-128": 1,
         "elast3d-96": 3}
MACHINE = {"parexp": "parexp: 2x EPYC 7443 (48 núcleos/nó)",
           "paralela": "paralela: 2x EPYC 7662 (128 núcleos/nó)"}
NUM = ["n", "nnz", "b", "np", "nodes", "ppn", "threads", "t_read", "t_csr", "t_part",
       "t_scatter", "t_bell", "t_halo", "nblocks", "slots", "fill_block", "fill_ell", "bell_mb",
       "csr_mb", "wd_max", "wo_max", "ghost_sum", "ghost_max", "neigh_max", "neigh_avg",
       "halo_kb", "work_imb", "spmv_err", "rss_mb", "t_reorder", "bw0", "bw1"]


# ---------------------------------------------------------------------------------
# Leitura
# ---------------------------------------------------------------------------------
def parse_run(d):
    """Um bloco por linha '### hh:mm:ss tag matriz b= nodes= ppn= np= threads= bind= extra'."""
    env = (d / "environment.txt").read_text(errors="replace") \
        if (d / "environment.txt").exists() else ""
    queue = "paralela" if "queue=paralela" in env else "parexp"
    m = re.search(r"UCX_TLS=(\S+)", env)
    ucx = m.group(1) if m and m.group(1) != "padrao" else "padrao"
    hdr, blocks, cur = {}, [], None
    for line in (d / "raw.log").read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("### ERRO"):
            if cur is not None:
                cur["error"] = True
            continue
        if line.startswith("### "):
            p = line.split()
            kv = dict(t.split("=", 1) for t in p[4:] if "=" in t and not t.startswith("--"))
            first_extra = next((i for i, t in enumerate(p[4:], 4) if t.startswith("bind=")), 3)
            extra = " ".join(p[first_extra + 1:])
            cur = dict(run=d.name, queue=queue, ucx=ucx, clock=p[1], tag=p[2], mlabel=p[3],
                       bind=kv.get("bind", ""), extra=extra, error=False, setup=None,
                       results=[], verify=None)
            blocks.append(cur)
            continue
        m = re.match(r"^H?(SETUP|RESULT|VERIFY),", line)
        if not m or cur is None:
            continue
        kind, vals = m.group(1), line.split(",")[1:]
        if line.startswith("H"):
            hdr[kind] = vals
        elif kind == "SETUP":
            cur["setup"] = dict(zip(hdr[kind], vals))
        elif kind == "RESULT":
            cur["results"].append(dict(zip(hdr[kind], vals)))
        else:
            cur["verify"] = dict(zip(hdr[kind], vals))
    return blocks


def variant_of(extra):
    """Opções que mudam o algoritmo (sem as de diagnóstico)."""
    t = [x for x in extra.split() if x not in ("--affinity", "--check-sym", "--setup-only")]
    return " ".join(t) if t else "padrão"


def load():
    rows, ver = [], []
    for d in sorted(p for p in RES.iterdir() if p.is_dir() and (p / "raw.log").exists()):
        if d.name.startswith("calib"):
            continue
        for k, blk in enumerate(parse_run(d)):
            if blk["tag"] == "aff" or blk["setup"] is None:
                continue
            s = blk["setup"]
            base = dict(run=blk["run"], queue=blk["queue"], ucx=blk["ucx"], blk=k, tag=blk["tag"],
                        matrix=s["matrix"], bind=blk["bind"], variant=variant_of(blk["extra"]),
                        error=blk["error"])
            base.update({c: float(s[c]) for c in NUM if c in s})
            res = pd.DataFrame(blk["results"])
            if res.empty:
                continue
            for c in ("iters", "t_solve", "t_iter", "spmv_max", "spmv_avg", "halo_max",
                      "halo_avg", "red_max", "red_avg", "vec_max", "vec_avg", "res_rec",
                      "converged"):
                res[c] = res[c].astype(float)
            for c in ("comm", "overlap", "prec", "cg", "kernel", "ell", "part", "reorder"):
                base[c] = res[c].iloc[0] if c in res else ""
            base.update(reps=len(res), iters=res.iters.median(), iters_min=res.iters.min(),
                        iters_max=res.iters.max(), converged=res.converged.min(),
                        t_solve=res.t_solve.median(), t_min=res.t_solve.min(),
                        t_max=res.t_solve.max(), t_iter=res.t_iter.median(),
                        ti_min=res.t_iter.min(), ti_max=res.t_iter.max(),
                        cv=100 * res.t_solve.std(ddof=1) / res.t_solve.mean()
                        if len(res) > 1 else 0.0)
            for c in ("spmv", "halo", "red", "vec"):
                base[f"{c}_it"] = (res[f"{c}_max"] / res.iters).median()
                base[f"{c}_avg_it"] = (res[f"{c}_avg"] / res.iters).median()
            v = blk["verify"] or {}
            for c in ("res_true", "err_rel", "err_inf", "kappa", "bound", "lmin", "lmax"):
                base[c] = float(v.get(c, "nan"))
            base["status"] = v.get("status", "SEM_VERIFY")
            base["within_bound"] = v.get("within_bound", "")
            base["cores"] = base["np"] * base["threads"]
            base["layout"] = f"{int(base['ppn'])}x{int(base['threads'])}"
            rows.append(base)
            if v:
                ver.append(dict(v, run=blk["run"], tag=blk["tag"], variant=base["variant"],
                                nodes=base["nodes"], ppn=base["ppn"]))
    return pd.DataFrame(rows), pd.DataFrame(ver)


# ---------------------------------------------------------------------------------
# Estilo (paleta categórica validada com a skill dataviz; identidade também por
# marcador e tracejado)
# ---------------------------------------------------------------------------------
PAL = ["#257de0", "#f47230", "#00b894", "#8e44ad", "#c0392b", "#e84393"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
MARK = ["o", "s", "^", "D", "v", "P"]
LS = ["-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1))]
CI = {m: i for i, m in enumerate(MATS)}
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


def mline(ax, x, y, m, label=True, lo=None, hi=None, **kw):
    i = CI[m]
    args = dict(color=PAL[i], marker=MARK[i], ls=LS[i], lw=1.2, ms=3.4, mfc="white", mew=0.9,
                label=m if label else None)
    args.update(kw)
    if lo is not None:
        ax.errorbar(x, y, yerr=[y - lo, hi - y], capsize=1.5, elinewidth=0.6, **args)
    else:
        ax.plot(x, y, **args)


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("figura:", name)


def default(s):
    return s[(s.variant == "padrão") & ~s.error]


# ---------------------------------------------------------------------------------
# Figuras
# ---------------------------------------------------------------------------------
def fig_node(s):
    """Um nó (parexp): (a) speedup x núcleos (MPI), (b) eficiência, (c) MPI x OpenMP."""
    d = default(s[(s.queue == "parexp") & (s.nodes == 1)])
    sw = d[d.tag == "cores"]
    hy = d[d.tag == "hybrid"]
    if sw.empty:
        return
    fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.05), gridspec_kw=dict(wspace=0.36))
    ticks = [1, 2, 4, 8, 16, 32, 48]
    comp = d[(d.tag.isin(["compact", "hybrid"])) & (d.threads == 1)]
    for m in MATS:
        dm = sw[sw.matrix == m].sort_values("cores")
        if dm.empty or 1 not in dm.cores.values:
            continue
        t1 = dm[dm.cores == 1].t_iter.iloc[0]
        sp = t1 / dm.t_iter
        mline(ax[0], dm.cores, sp, m, lo=t1 / dm.ti_max, hi=t1 / dm.ti_min)
        mline(ax[1], dm.cores, sp / dm.cores, m, label=False)
        dc = comp[comp.matrix == m].sort_values("cores")
        if not dc.empty:  # processos compactos (preenchem um domínio NUMA por vez)
            for a, y in ((ax[0], t1 / dc.t_iter), (ax[1], t1 / dc.t_iter / dc.cores)):
                a.plot(dc.cores, y, ls="none", marker="x", ms=4.2, mew=1.1, color=PAL[CI[m]])
    ax[0].plot([], [], ls="none", marker="x", color=TEXT2, label="compacto")
    ax[0].plot(ticks, ticks, color=TEXT2, lw=0.7, ls=":", label="ideal")
    ax[0].set_ylabel("Speedup $T_1/T_p$ (por iteração)")
    ax[1].set_ylabel("Eficiência $T_1/(p\\,T_p)$")
    ax[1].axhline(1, color=TEXT2, lw=0.7)
    ax[1].set_ylim(0, 1.8)
    for a in ax[:2]:
        log2_axis(a, ticks)
        a.set_xlabel("Processos MPI (1 thread)")
    log2_axis(ax[0], ticks, "y")
    style(ax[0], "(a) escalabilidade forte no nó")
    style(ax[1], "(b) eficiência")
    lay = [(48, 1), (24, 2), (16, 3), (12, 4), (8, 6), (4, 12), (2, 24), (1, 48)]
    for m in MATS:
        dm = hy[hy.matrix == m]
        if dm.empty:
            continue
        ref = dm[(dm.ppn == 48) & (dm.threads == 1)].t_iter
        if ref.empty:
            continue
        xs, ys = [], []
        for k, (p, t) in enumerate(lay):
            r = dm[(dm.ppn == p) & (dm.threads == t)]
            if not r.empty:
                xs.append(k)
                ys.append(ref.iloc[0] / r.t_iter.iloc[0])
        mline(ax[2], np.array(xs), np.array(ys), m, label=False)
    ax[2].axhline(1, color=TEXT2, lw=0.7)
    ax[2].set_xticks(range(len(lay)))
    ax[2].set_xticklabels([f"{p}x{t}" for p, t in lay], rotation=45, ha="right")
    ax[2].set_xlabel("Processos x threads (48 núcleos)")
    ax[2].set_ylabel("Speedup relativo a 48x1")
    style(ax[2], "(c) MPI x OpenMP")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=7, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.98),
               columnspacing=1.2, handlelength=2.2)
    save(fig, "node_scaling")


RC_ENV = "UCX_TLS=self,sm,rc_x UCX_MAX_RNDV_LANES=1 UCX_CMA_BW=100000MBs"


def fig_multi(s):
    """Entre nós (fila paralela, 128 núcleos/nó): (a) speedup com 16x8 por nó,
    (b) tempo por iteração dos arranjos por nó e das duas seleções do UCX,
    (c) decomposição do tempo. Usa a seleção RC + CMA (tag nodesrc) se existir."""
    p = s[(s.queue == "paralela") & ~s.error]
    ud = p[(p.tag == "nodes") & (p.variant == "padrão")]
    rc = p[p.tag == "nodesrc"]
    d = rc if not rc.empty else ud
    if d.empty:
        return
    fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.15), gridspec_kw=dict(wspace=0.4))
    a = ax[0]
    dq = d[d.layout == "16x8"]
    for m in MATS:
        dm = dq[dq.matrix == m].sort_values("nodes")
        if dm.empty or 1 not in dm.nodes.values:
            continue
        t1 = dm[dm.nodes == 1].t_iter.iloc[0]
        mline(a, dm.nodes, t1 / dm.t_iter, m, lo=t1 / dm.ti_max, hi=t1 / dm.ti_min)
    nn = sorted(dq.nodes.unique())
    a.plot(nn, nn, color=TEXT2, lw=0.7, ls=":", label="ideal")
    a.set_xticks(nn)
    a.set_xlabel("Nós (16 proc. x 8 threads)")
    a.set_ylabel(r"Speedup $T_{1\,nó}/T$ (por iteração)")
    style(a, "(a) escalabilidade forte")
    # (b) arranjos por nó (RC + CMA) e 128x1 com sm + UD, para consph e elast3d-96
    a = ax[1]
    lays = [("128x1", "--", "s"), ("16x8", "-", "o"), ("2x64", ":", "^")]
    for m in ("consph", "elast3d-96"):
        for lay, ls, mk in lays:
            dm = d[(d.matrix == m) & (d.layout == lay)].sort_values("nodes")
            if not dm.empty:
                a.plot(dm.nodes, dm.t_iter * 1e6, color=PAL[CI[m]], ls=ls, marker=mk, lw=1.1,
                       ms=3.2, mfc="white", mew=0.9)
        if not rc.empty:
            dm = ud[(ud.matrix == m) & (ud.layout == "128x1")].sort_values("nodes")
            a.plot(dm.nodes, dm.t_iter * 1e6, color=PAL[CI[m]], ls="--", marker="x", lw=0.8,
                   ms=3.5, alpha=0.55)
        r = d[(d.matrix == m) & (d.layout == "16x8")].sort_values("nodes")
        if not r.empty:
            a.text(r.nodes.iloc[-1] + 0.15, r.t_iter.iloc[-1] * 1e6, m, fontsize=6,
                   color=TEXT, va="center")
    for lay, ls, mk in lays:
        a.plot([], [], color=TEXT2, ls=ls, marker=mk, mfc="white", label=lay)
    if not rc.empty:
        a.plot([], [], color=TEXT2, ls="--", marker="x", alpha=0.55, label="128x1, sm+UD")
    a.set_yscale("log")
    a.set_xticks(nn)
    a.set_xlim(0.8, 5.3)
    a.set_ylim(top=a.get_ylim()[1] * 4)
    a.set_xlabel("Nós")
    a.set_ylabel(r"Tempo por iteração ($\mu$s)")
    a.legend(frameon=False, fontsize=5.8, loc="upper left", ncol=2, columnspacing=0.8,
             handlelength=2.2)
    style(a, "(b) arranjos e transporte")
    # (c) decomposição (média entre processos; soma = tempo por iteração)
    a = ax[2]
    parts = [("spmv_avg_it", "SpMV", PAL[0]), ("halo_avg_it", "halo", PAL[1]),
             ("red_avg_it", "Allreduce", PAL[3]), ("vec_avg_it", "vetores", PAL[5])]
    xt, xl, x = [], [], 0
    for m in ("consph", "thermal2", "elast3d-96"):
        dm = dq[dq.matrix == m].sort_values("nodes")
        if dm.empty:
            continue
        ref = dm.t_iter.iloc[0]
        x0 = x
        for _, r in dm.iterrows():
            bottom = 0
            for c, lab, col in parts:
                v = r[c] / ref
                a.bar(x, v, bottom=bottom, color=col, width=0.8, edgecolor="white", lw=0.6,
                      label=lab if (x == 0) else None)
                bottom += v
            xt.append(x)
            xl.append(f"{int(r.nodes)}")
            x += 1
        a.text((x0 + x - 1) / 2, 1.0, m, ha="center", va="bottom", fontsize=6.3,
               color=TEXT, transform=a.get_xaxis_transform())
        x += 0.7
    a.set_xticks(xt)
    a.set_xticklabels(xl)
    a.set_xlabel("Nós (16x8 por nó)")
    a.set_ylabel("Tempo/iteração rel. a 1 nó")
    a.set_ylim(0, 1.75)
    a.legend(frameon=False, fontsize=5.8, loc="upper right", ncol=2, columnspacing=0.8,
             handlelength=1.2)
    style(a, None)
    a.set_title("(c) decomposição do tempo", loc="left", color=TEXT, pad=9)
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=7, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.98),
               columnspacing=1.2, handlelength=2.2)
    save(fig, "multi_scaling")


def fig_blocks(s):
    """Tamanho de bloco: tempo por iteração e memória relativos a b=1."""
    d = s[s.tag.isin(["block", "blockh"]) & ~s.error]
    if d.empty:
        return
    fig, ax = plt.subplots(1, 3, figsize=(7.1, 1.95), gridspec_kw=dict(wspace=0.36))
    for m in MATS:
        dm = d[(d.matrix == m) & (d.tag == "block")].sort_values("b")
        if dm.empty or 1 not in dm.b.values:
            continue
        t1 = dm[dm.b == 1].t_iter.iloc[0]
        mline(ax[0], dm.b, dm.t_iter / t1, m)
        mline(ax[1], dm.b, dm.bell_mb / dm.csr_mb, m, label=False)
    ax[0].axhline(1, color=TEXT2, lw=0.7)
    ax[0].set_ylabel("Tempo/iteração rel. a b=1")
    log2_axis(ax[0], [0.5, 1, 2, 4, 8, 16], "y")
    style(ax[0], "(a) tempo, 1 nó 48x1")
    ax[1].axhline(1, color=TEXT2, lw=0.7)
    ax[1].set_ylabel("Memória BELL / CSR")
    ax[1].set_yscale("log", base=2)
    ax[1].yaxis.set_major_formatter(ScalarFormatter())
    style(ax[1], "(b) memória")
    for a in ax[:2]:
        a.set_xlabel("Tamanho do bloco b")
        a.set_xticks([1, 2, 3, 4, 6, 8])
    # (c) microbenchmark da troca de vizinhos: seleção padrão do UCX x sm+UD
    bench = load_bench()
    a = ax[2]
    for k, (np_, cfg, lab) in enumerate(((48, "padrão", "1 nó, UCX padrão"),
                                         (48, "self,sm,ud_x", "1 nó, sm + UD"),
                                         (96, "padrão", "2 nós, UCX padrão"),
                                         (96, "self,sm,ud_x", "2 nós, sm + UD"))):
        r = bench[(bench.queue == "parexp") & (bench.np == np_) & (bench.cfg == cfg)
                  & (bench.kind == "halo")]
        if r.empty:
            continue
        col = PAL[0] if cfg == "padrão" else PAL[2]
        a.plot(r.bytes / 1024, r.us, color=col, ls="-" if np_ == 48 else "--",
               marker="o" if np_ == 48 else "s", lw=1.2, ms=3.2, mfc="white", mew=0.9,
               label=lab)
    a.set_xscale("log", base=4)
    a.set_yscale("log")
    a.xaxis.set_major_formatter(ScalarFormatter())
    a.set_xlabel("Mensagem por vizinho (KiB)")
    a.set_ylabel("Tempo da troca ($\\mu$s)")
    a.set_ylim(top=a.get_ylim()[1] * 12)
    a.legend(frameon=False, fontsize=6, loc="upper left", ncol=2, columnspacing=0.8,
             handlelength=1.8)
    style(a, "(c) troca de vizinhos (48 proc./nó)")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=6, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.98),
               columnspacing=1.2, handlelength=2.2)
    save(fig, "blocks_comm")


def load_bench():
    """results/mpibench*.txt: blocos '=== np=N VAR=... ' seguidos de linhas BENCH."""
    rows = []
    for f in sorted(RES.glob("mpibench*.txt")):
        np_, cfg = None, None
        queue = "paralela" if "mpibench3" in f.name else "parexp"
        for line in f.read_text(errors="replace").splitlines():
            if line.startswith("=== np="):
                np_ = int(re.match(r"=== np=(\d+)", line).group(1))
                m = re.search(r"UCX_TLS=(\S+)", line)
                extra = "UCX_MAX_RNDV_LANES" in line or "RNDV_SCHEME" in line
                cfg = (m.group(1) if m else "padrão") + (" (1 via)" if extra else "")
                t = re.search(r"UCX_RNDV_THRESH=(\S+)", line)
                cfg += f" (rndv {t.group(1)})" if t else ""
                if "np=48 (1 nó)" in line or ("mpibench_" in f.name and np_ == 48):
                    np_ = 48
            elif line.startswith("BENCH,") and np_:
                _, kind, b, us, mbps = line.split(",")
                rows.append(dict(file=f.name, queue=queue, np=np_, cfg=cfg, kind=kind,
                                 bytes=int(b), us=float(us), mbps=float(mbps)))
    b = pd.DataFrame(rows)
    if not b.empty:
        b = b.groupby(["queue", "np", "cfg", "kind", "bytes"], as_index=False).us.median()
        b.to_csv(RES / "mpibench_summary.csv", index=False)
    return b


# ---------------------------------------------------------------------------------
# Tabelas (LaTeX)
# ---------------------------------------------------------------------------------
def fmt(x, nd=2):
    if pd.isna(x):
        return "--"
    return f"{x:.{nd}f}".replace(".", "{,}")


def sci(x):
    if pd.isna(x):
        return "--"
    m, e = f"{x:.1e}".split("e")
    return f"${m.replace('.', '{,}')}\\cdot10^{{{int(e)}}}$"


def tab_matrices(s):
    """Matriz, tamanho, blocos, convergência, validação e tempos de montagem (1 nó, 48x1)."""
    d = default(s[(s.queue == "parexp") & (s.nodes == 1) & (s.ppn == 48) & (s.threads == 1)])
    d = d[d.tag.isin(["hybrid", "block"]) & d.bind.str.startswith("core:")]
    lines = []
    for m in MATS[:5]:
        r = d[(d.matrix == m) & (d.b == NAT_B[m])]
        if r.empty:
            continue
        tmed = r.t_solve.median()
        r = r.iloc[-1].copy()
        r["t_solve"] = tmed
        prep = r.t_read + r.t_csr + r.t_reorder
        dist = r.t_part + r.t_scatter + r.t_bell + r.t_halo
        lines.append(
            f"{m} & {r.n / 1e6:.3f}".replace(".", "{,}") + f" & {fmt(r.nnz / 1e6, 1)} & "
            f"{fmt(r.nnz / r.n, 0)} & {int(r.b)} & {fmt(r.fill_block)} & {fmt(r.fill_ell)} & "
            f"{int(r.iters)} & {sci(r.kappa)} & {sci(r.res_true)} & {sci(r.err_rel)} & "
            f"{fmt(prep)} & {fmt(dist)} & {fmt(r.t_solve)} \\\\")
    (TAB / "matrices.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("tabela: matrices", len(lines))


def tab_variants(s):
    """Tempo por iteração de cada variante relativo à configuração padrão."""
    out = []
    x = "$\\times$"
    groups = [("parexp", 1, 48, 1, f"parexp, 1 nó, 48{x}1"),
              ("parexp", 1, 8, 6, f"parexp, 1 nó, 8{x}6"),
              ("parexp", 4, 48, 1, f"parexp, 4 nós, 48{x}1"),
              ("parexp", 4, 8, 6, f"parexp, 4 nós, 8{x}6"),
              ("paralela", 4, 128, 1, f"paralela, 4 nós, 128{x}1"),
              ("paralela", 4, 16, 8, f"paralela, 4 nós, 16{x}8")]
    variants = [("--reorder none", "sem RCM"),
                ("--comm allgather", "\\code{Allgatherv} do vetor"),
                ("--overlap 0", "sem sobreposição"),
                ("--part rows", "partição por linhas"),
                ("--cg single", "CG de 1 redução"),
                ("--ell full", "\\code{--ell full}"),
                ("--prec jacobi", "Jacobi: tempo total (iter.)"),
                ("UCX_TLS=all", "UCX padrão"),
                (RC_ENV, "UCX: sm + RC (1 via)")]
    # mesma matriz, bloco natural e processos compactos (-bind-to core:T)
    base_all = s[~s.error & (s.b == s.matrix.map(NAT_B)) & s.bind.str.startswith("core:")]
    for q, nodes, ppn, th, label in groups:
        g = base_all[(base_all.queue == q) & (base_all.nodes == nodes) & (base_all.ppn == ppn)
                     & (base_all.threads == th)]
        if g.empty:
            continue
        head = len(out)
        ref = g[g.variant == "padrão"].groupby("matrix").t_iter.median()
        reft = g[g.variant == "padrão"].groupby("matrix").t_solve.median()
        refi = g[g.variant == "padrão"].groupby("matrix").iters.median()
        for v, desc in variants:
            gv = g[g.variant == v]
            if gv.empty:
                continue
            cells = []
            for m in MATS:
                r = gv[gv.matrix == m]
                if r.empty or m not in ref:
                    cells.append("--")
                elif v == "--prec jacobi":
                    cells.append(f"{fmt(r.t_solve.median() / reft[m])} "
                                 f"({int(r.iters.median())}/{int(refi[m])})")
                else:
                    cells.append(fmt(r.t_iter.median() / ref[m]))
            out.append(f"\\quad {desc} & " + " & ".join(cells) + " \\\\")
        if len(out) > head:
            out.insert(head, f"\\multicolumn{{7}}{{l}}{{\\emph{{{label}}}}} \\\\")
    (TAB / "variants.tex").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("tabela: variants", len(out))


def main():
    s, ver = load()
    if s.empty:
        print("sem resultados")
        return
    s.to_csv(RES / "summary.csv", index=False)
    ver.to_csv(RES / "verify_all.csv", index=False)
    bad = s[(s.status != "OK") | s.error]
    print(f"{len(s)} configurações, {int(s.reps.sum())} resoluções; "
          f"{len(bad)} sem status OK")
    if not bad.empty:
        print(bad[["run", "tag", "matrix", "b", "np", "threads", "variant", "status"]])
    fig_node(s)
    fig_multi(s)
    fig_blocks(s)
    tab_matrices(s)
    tab_variants(s)


if __name__ == "__main__":
    main()
