# Describes each cluster of a GloVe clustering by its most frequent member words.
# usage: python3 scripts/glove_clusters.py data/glove_300d results/glove_hyb.bin K
# GloVe's text file is sorted by word frequency and convert_glove.py shuffled it with
# default_rng(0), so the original frequency rank of row i is perm[i].
# (The words closest to a centroid are mostly rare tokens with small, noisy vectors,
#  which is why frequency is used to describe clusters; both are printed.)
import sys
import numpy as np
from sklearn.metrics import pairwise_distances_argmin_min

prefix, cfile, K = sys.argv[1], sys.argv[2], int(sys.argv[3])
N, D = np.fromfile(prefix + ".bin", dtype=np.int64, count=2)
X = np.fromfile(prefix + ".bin", dtype=np.float32, offset=16).reshape(N, D)
C = np.fromfile(cfile, dtype=np.float32).reshape(K, D)
words = open(prefix + ".words", encoding="utf-8").read().split("\n")
rank = np.random.default_rng(0).permutation(N)   # same permutation as convert_glove.py

lab, dist = pairwise_distances_argmin_min(X, C)
print("cluster,size,most_frequent_words,closest_to_centroid")
for c in np.argsort([-np.sum(lab == k) for k in range(K)]):
    members = np.where(lab == c)[0]
    freq = members[np.argsort(rank[members])[:12]]
    close = members[np.argsort(dist[members])[:6]]
    print(f'{c},{len(members)},"{" ".join(words[i] for i in freq)}","{" ".join(words[i] for i in close)}"')
