import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------- 1) schedule study ----------
rows = list(csv.DictReader(open("results/sched_1m_d50.csv")))
scheds = ["static", "dynamic:100", "dynamic:1000", "dynamic:10000", "guided"]
layouts = ["1x14", "7x2"]

def lookup(layout, sch):
    r, t = layout.split("x")
    for row in rows:
        if row["ranks"] == r and row["threads"] == t and row["schedule"] == sch:
            return float(row["loop_s"])

plt.figure(figsize=(8, 4))
width = 0.16
for i, sch in enumerate(scheds):
    xs = [j + (i - 2) * width for j in range(len(layouts))]
    plt.bar(xs, [lookup(l, sch) for l in layouts], width, label=sch)
plt.xticks(range(len(layouts)), ["1 rank x 14 threads", "7 ranks x 2 threads"])
plt.ylabel("loop time (s)")
plt.title("OpenMP schedule comparison, 1M x 50, K=16")
plt.legend(title="schedule", fontsize=8)
plt.tight_layout()
plt.savefig("results/schedule_1m_d50.png", dpi=150)

# ---------- 2) weak scaling ----------
rows = list(csv.DictReader(open("results/weak_d50.csv")))
workers = sorted({int(r["workers"]) for r in rows})
def series(mode):
    return [float(r["loop_s"]) for w in workers for r in rows
            if int(r["workers"]) == w and r["mode"] == mode]
mpi, hyb = series("mpi"), series("hybrid")

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(workers, mpi, "o-", label="MPI (p ranks x 1 thread)")
ax[0].plot(workers, hyb, "s-", label="hybrid (1 rank x p threads)")
ax[0].axhline(hyb[0], color="k", ls="--", label="ideal (flat)")
ax[0].set_xlabel("workers (100K points each)")
ax[0].set_ylabel("loop time (s)")
ax[0].set_ylim(bottom=0)
ax[0].set_title("Weak scaling: time")
ax[0].legend(fontsize=8)

ax[1].plot(workers, [hyb[0] / t for t in hyb], "s-", label="hybrid")
ax[1].plot(workers, [hyb[0] / t for t in mpi], "o-", label="MPI")
ax[1].axhline(1.0, color="k", ls="--")
ax[1].set_xlabel("workers")
ax[1].set_ylabel("efficiency = T(1 hybrid) / T(p)")
ax[1].set_title("Weak scaling: efficiency")
ax[1].legend(fontsize=8)
plt.tight_layout()
plt.savefig("results/weak_d50.png", dpi=150)
print("saved results/schedule_1m_d50.png and results/weak_d50.png")
