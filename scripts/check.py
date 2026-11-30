import sys
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.metrics.pairwise import pairwise_distances_argmin_min

data, K, labels_file = sys.argv[1], int(sys.argv[2]), sys.argv[3]
cfiles = sys.argv[4:]

N, D = np.fromfile(data, dtype=np.int64, count=2)
X = np.fromfile(data, dtype=np.float32, offset=16).reshape(N, D)
# pass "-" as the labels file for real data without ground-truth labels
true = None if labels_file == "-" else np.fromfile(labels_file, dtype=np.int32)
cents = [np.fromfile(f, dtype=np.float32).reshape(K, D) for f in cfiles]

for f, C in zip(cfiles, cents):
    lab, dmin = pairwise_distances_argmin_min(X, C)
    inertia = float(np.sum(dmin.astype(np.float64) ** 2))
    ari = adjusted_rand_score(true, lab) if true is not None else float("nan")
    km = KMeans(n_clusters=K, init=C, n_init=1, max_iter=1, tol=0,
                algorithm="lloyd").fit(X)
    shift = float(np.abs(km.cluster_centers_ - C).max())
    print(f"{f}: inertia={inertia:.6e}  ARI={ari:.4f}  sklearn_step_shift={shift:.2e}")

for f, C in zip(cfiles[1:], cents[1:]):
    # same init and same seed means same cluster order, so compare directly
    print(f"max |{f} - {cfiles[0]}| = {np.abs(C - cents[0]).max():.2e}")
