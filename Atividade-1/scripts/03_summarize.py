#!/usr/bin/env python3
"""
Passo 4: consolida os logs do osu_bench.pbs (nativo x contêiner).

Lê results/run_<JOBID>/{native,container}/osu_{latency,bw}_rep*.log, ignora
linhas de comentário ("#", "##") e avisos, e grava em results/run_<JOBID>/:
  - summary.csv : média, desvio-padrão, mín. e máx. das repetições por
                  (teste, cenário, tamanho), e a razão contêiner/nativo
  - ib_check.txt: bytes transmitidos pela porta InfiniBand em cada cenário

    python scripts/03_summarize.py results/run_1048013
"""
import csv
import re
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

run = Path(sys.argv[1])
data = defaultdict(list)  # (teste, cenário, tamanho) -> [valores das repetições]
for sc in ("native", "container"):
    for log in sorted((run / sc).glob("osu_*_rep*.log")):
        test = re.match(r"osu_(\w+?)_rep\d+", log.stem).group(1)
        lines = log.read_text(errors="replace").splitlines()
        if "## exit=0" not in lines:
            sys.exit(f"ERRO: {log} não terminou com exit=0")
        for line in lines:
            m = re.fullmatch(r"\s*(\d+)\s+([\d.]+)\s*", line)
            if m:
                data[(test, sc, int(m[1]))].append(float(m[2]))

rows = []
for test, unit in (("latency", "us"), ("bw", "MB/s")):
    for size in sorted({k[2] for k in data if k[0] == test}):
        nat, ctr = data[(test, "native", size)], data[(test, "container", size)]
        row = {"test": test, "unit": unit, "size_bytes": size, "reps": len(nat)}
        for sc, v in (("native", nat), ("container", ctr)):
            row |= {f"{sc}_mean": st.mean(v), f"{sc}_std": st.stdev(v) if len(v) > 1 else 0.0,
                    f"{sc}_min": min(v), f"{sc}_max": max(v)}
        row["ratio_container_native"] = row["container_mean"] / row["native_mean"]
        rows.append(row)

with open(run / "summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    for r in rows:
        w.writerow({k: f"{v:.4f}" if isinstance(v, float) else v for k, v in r.items()})

# Verificação do InfiniBand: port_xmit_data (unidades de 4 bytes) antes/depois
out = []
for sc in ("native", "container"):
    txt = (run / "check" / f"ib_check_{sc}.log").read_text(errors="replace")
    cnt = defaultdict(list)
    for rank, host, val in re.findall(r"^\[(\d)\] (\S+) (\d+)$", txt, re.M):
        cnt[host].append(int(val))
    expected = int(re.search(r"= (\d+) bytes", txt)[1])
    transports = sorted(set(re.findall(r"\|\s*([a-z_0-9]+/\S+)\s*\|", txt)))
    out.append(f"[{sc}] transportes UCX escolhidos: {', '.join(transports)}")
    for host, (before, after) in cnt.items():
        sent = (after - before) * 4
        out.append(f"[{sc}] {host}: {sent:,} bytes transmitidos "
                   f"({100 * sent / expected:.1f}% dos {expected:,} esperados do emissor)")
(run / "ib_check.txt").write_text("\n".join(out) + "\n")

print("\n".join(out), "\n")
print(f"{'teste':8} {'tamanho':>9} {'nativo':>18} {'contêiner':>18} {'ctr/nat':>8}")
for r in rows:
    if r["size_bytes"] in (1, 8, 64, 1024, 8192, 65536, 1048576, 4194304):
        print(f"{r['test']:8} {r['size_bytes']:>9} "
              f"{r['native_mean']:>10.2f} ±{r['native_std']:>6.2f} "
              f"{r['container_mean']:>10.2f} ±{r['container_std']:>6.2f} {r['ratio_container_native']:>8.3f}")
