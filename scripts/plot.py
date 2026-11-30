import csv, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

src = sys.argv[1]
tag = sys.argv[2]

rows = list(csv.DictReader(open(src)))
for r in rows:
    r["ranks"] = int(r["ranks"]); r["threads"] = int(r["threads"])
    r["t"] = float(r["loop_s"]); r["cores"] = r["ranks"] * r["threads"]

t_seq = next(r["t"] for r in rows if r["version"] == "seq")
t_mpi1 = next(r["t"] for r in rows if r["version"] == "mpi" and r["ranks"] == 1)

mpi = [r for r in rows if r["version"] == "mpi"]
cores = [r["cores"] for r in mpi]
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(cores, cores, "k--", label="ideal")
ax[0].plot(cores, [t_seq / r["t"] for r in mpi], "o-", label="vs sequential")
ax[0].plot(cores, [t_mpi1 / r["t"] for r in mpi], "s-", label="vs MPI 1 rank")
ax[0].set_xlabel("MPI ranks"); ax[0].set_ylabel("speedup"); ax[0].legend()
ax[0].set_title("MPI-only speedup")
ax[1].plot(cores, [t_mpi1 / r["t"] / r["cores"] for r in mpi], "s-")
ax[1].axhline(1.0, color="k", ls="--")
ax[1].set_xlabel("MPI ranks"); ax[1].set_ylabel("efficiency (vs MPI 1 rank)")
ax[1].set_title("MPI-only parallel efficiency")
plt.tight_layout(); plt.savefig(f"results/scaling_{tag}.png", dpi=150)

hyb = [r for r in rows if r["version"] == "hybrid"]
labels = [f'{r["ranks"]}x{r["threads"]}' for r in hyb]
plt.figure(figsize=(6, 4))
plt.bar(labels, [r["t"] for r in hyb])
plt.xlabel("MPI ranks x OpenMP threads"); plt.ylabel("loop time (s)")
plt.title("Config sweep at 14 cores")
plt.tight_layout(); plt.savefig(f"results/config_sweep_{tag}.png", dpi=150)
print("saved plots in results/")
