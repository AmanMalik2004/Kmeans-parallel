# Downloads Covertype via scikit-learn, standardizes features, writes our format.
# usage: python3 scripts/convert_covtype.py data/covtype_d54
# Output: data/covtype_d54.bin and data/covtype_d54.labels (cover type 0..6)
import sys
import numpy as np
from sklearn.datasets import fetch_covtype
from sklearn.preprocessing import StandardScaler

out = sys.argv[1]
ds = fetch_covtype()
# Features have very different units (metres, degrees, 0/1 flags), so standardize.
X = StandardScaler().fit_transform(ds.data).astype(np.float32)
y = (ds.target - 1).astype(np.int32)

perm = np.random.default_rng(0).permutation(len(X))
X, y = X[perm], y[perm]

N, D = X.shape
with open(out + ".bin", "wb") as f:
    np.array([N, D], dtype=np.int64).tofile(f)
    X.tofile(f)
y.tofile(out + ".labels")
print(f"wrote {out}.bin  N={N} D={D}")
