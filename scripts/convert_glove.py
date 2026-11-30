# Converts a GloVe zip (glove.6B.zip, glove.42B.300d.zip, ...) to our binary format.
# usage: python3 scripts/convert_glove.py raw/glove.6B.zip data/glove_300d
#        python3 scripts/convert_glove.py raw/glove.42B.300d.zip data/glove42b_300d
# Output: <out>.bin   (int64 N, int64 D, then N*D float32)
#         <out>.words (one word per line, same order as rows)
# GloVe files are sorted by word frequency, and K-Means++ init samples the FIRST 200K rows,
# so rows are shuffled with default_rng(0); row i had frequency rank perm[i].
import sys, zipfile
import numpy as np

zip_path, out = sys.argv[1], sys.argv[2]
D = 300
with zipfile.ZipFile(zip_path) as z:
    names = [n for n in z.namelist() if n.endswith(f"{D}d.txt")]
    name = names[0]
    with z.open(name) as f:
        N = sum(1 for _ in f)
    X = np.empty((N, D), dtype=np.float32)
    words = []
    with z.open(name) as f:
        for i, line in enumerate(f):
            parts = line.decode("utf-8", errors="replace").rstrip().split(" ")
            words.append(" ".join(parts[:-D]))
            X[i] = np.asarray(parts[-D:], dtype=np.float32)

perm = np.random.default_rng(0).permutation(N)
with open(out + ".bin", "wb") as f:
    np.array([N, D], dtype=np.int64).tofile(f)
    for s in range(0, N, 100_000):            # write shuffled rows in chunks (no second full copy)
        X[perm[s:s + 100_000]].tofile(f)
with open(out + ".words", "w", encoding="utf-8") as f:
    f.write("\n".join(words[i] for i in perm))
print(f"wrote {out}.bin  N={N} D={D}  (from {name})")
