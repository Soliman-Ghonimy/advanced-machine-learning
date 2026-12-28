# ===================================================================
# ch03_experiments.py -- the breast cancer data of Chapter 3:
# the two classifiers over 200 splits, bootstrap error of the AUC,
# precision at the chosen threshold.  Writes ch03_results.json.
# Data: Breast Cancer Wisconsin (Diagnostic), UCI, CC BY 4.0.
# ===================================================================
import json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "ch03_roc.py")).read().split("half = ")[0]
exec(src)
res = {}
def one(seed, cols):
    p = np.random.default_rng(seed).permutation(len(y)); tr, te = p[:284], p[284:]
    a, b = X[tr][:, cols], X[te][:, cols]
    s0, s = score(a, y[tr], a), score(a, y[tr], b)
    t = np.quantile(s0[y[tr] == 1], 0.05, method="lower"); r = s >= t
    return s, y[te], r
for name, cols in (("A", [1, 4]), ("B", [0])):
    R = []
    for k in range(200):
        s, q, r = one(k, cols); R.append([auc(s, q), r[q == 1].mean(), r[q == 0].mean(), q[r].mean()])
    R = np.array(R); s, q, r = one(0, cols)
    res[name] = {"mean": R.mean(0).tolist(), "sd": R.std(0).tolist(), "first": R[0].tolist(),
                 "count": [int(r[q == 1].sum()), int((q == 1).sum()), int(r[q == 0].sum()), int((q == 0).sum())]}
    g = np.random.default_rng(1); B = []
    for _ in range(2000):
        i = g.integers(0, len(q), len(q)); B.append(auc(s[i], q[i]))
    res[name]["boot_sd"] = float(np.std(B))
sA, q, _ = one(0, [1, 4]); sB, _, _ = one(0, [0]); g = np.random.default_rng(1)
D = [auc(sB[i], q[i]) - auc(sA[i], q[i]) for i in (g.integers(0, len(q), len(q)) for _ in range(2000))]
res["diff_ci"] = np.quantile(D, [.025, .975]).tolist()
json.dump(res, open(os.path.join(HERE, "ch03_results.json"), "w"), indent=1); print(json.dumps(res, indent=1))
