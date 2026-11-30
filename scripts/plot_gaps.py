# Figures for the real-data / large-scale / multi-node / memory experiments.
# usage: python3 scripts/plot_gaps.py   (reads results/*.csv, writes results/*.png)
import csv, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def rows(path):
    return list(csv.DictReader(open(path))) if os.path.exists(path) else []


def best_hybrid(rs):
    h = [r for r in rs if r["version"] == "hybrid"]
    return min(h, key=lambda r: float(r["loop_s"])) if h else None


def t(rs, version, ranks=None):
    for r in rs:
        if r["version"] == version and (ranks is None or int(r["ranks"]) == ranks):
            return float(r["loop_s"])


# 1) loop time vs N at D=50 (linear-growth check)
pts = [(1, "results/rerun_1m_d50.csv"), (5, "results/big_5m_d50.csv"), (10, "results/big_10m_d50.csv")]
data = [(n, rows(p)) for n, p in pts if rows(p)]
if len(data) >= 2:
    ns = [n for n, _ in data]
    seq = [t(r, "seq") for _, r in data]
    mpi1 = [t(r, "mpi", 1) for _, r in data]
    hyb = [float(best_hybrid(r)["loop_s"]) for _, r in data]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(ns, seq, "o-", label="sequential")
    ax[0].plot(ns, mpi1, "s-", label="MPI, 1 rank")
    ax[0].plot(ns, hyb, "^-", label="best hybrid (14 workers)")
    ax[0].plot(ns, [seq[0] * n / ns[0] for n in ns], "k--", lw=1, label="linear from 1M (seq)")
    ax[0].set_xlabel("N (millions of points), D=50, K=16")
    ax[0].set_ylabel("loop time, 10 iterations (s)")
    ax[0].set_title("Time grows linearly with N")
    ax[0].legend(fontsize=8)
    ax[1].plot(ns, [a / b for a, b in zip(mpi1, hyb)], "^-", label="best hybrid vs MPI 1 rank")
    ax[1].plot(ns, [a / b for a, b in zip(seq, hyb)], "o-", label="best hybrid vs sequential")
    ax[1].set_xlabel("N (millions of points)")
    ax[1].set_ylabel("speedup")
    ax[1].set_ylim(bottom=0)
    ax[1].set_title("Speedup at 14 workers vs problem size")
    ax[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig("results/growth_d50.png", dpi=150)
    plt.close()

# 2) emulated multi-node
mn = rows("results/multinode_emulated_10m_d50.csv")
if mn:
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for mode, mk in (("mpi", "o-"), ("hybrid", "s-")):
        r = [x for x in mn if x["mode"] == mode]
        nodes = [int(x["nodes"]) for x in r]
        lab = "MPI-only (3 ranks/node)" if mode == "mpi" else "hybrid (1 rank x 3 threads/node)"
        ax[0].plot(nodes, [float(x["loop_s"]) for x in r], mk, label=lab)
        ax[1].plot(nodes, [float(x["comm_s"]) for x in r], mk, label=lab)
    ax[0].set_xlabel("nodes"); ax[0].set_ylabel("loop time, 10 iterations (s)")
    ax[0].set_title("Emulated cluster, 10M x 50, 1 Gbit/s links"); ax[0].set_xticks([1, 2, 4])
    ax[0].set_ylim(bottom=0); ax[0].legend(fontsize=8)
    ax[1].set_xlabel("nodes"); ax[1].set_ylabel("time in MPI_Allreduce (s)")
    ax[1].set_title("Communication time"); ax[1].set_xticks([1, 2, 4]); ax[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig("results/multinode_emulated_10m_d50.png", dpi=150)
    plt.close()

# 3) memory footprint per layout
for tag in ("1m_d768", "1m_d50"):
    mem = rows(f"results/memory_{tag}.csv")
    if not mem:
        continue
    labels = ["seq" if r["version"] == "seq" else f'{r["version"]} {r["ranks"]}x{r["threads"]}' for r in mem]
    vals = [float(r["total_rss_mib"]) for r in mem]
    colors = ["#888888" if r["version"] == "seq" else "#1f77b4" if r["version"] == "mpi" else "#ff7f0e" for r in mem]
    plt.figure(figsize=(9, 4))
    plt.bar(labels, vals, color=colors)
    plt.axhline(float(mem[0]["data_mib"]), color="k", ls="--", lw=1, label="dataset size")
    plt.ylabel("total peak memory, all ranks (MiB)")
    plt.title(f"Memory footprint by layout ({ {'1m_d768': '1M x 768', '1m_d50': '1M x 50'}[tag] })")
    plt.xticks(rotation=30, ha="right")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"results/memory_{tag}.png", dpi=150)
    plt.close()

print("saved figures in results/")
