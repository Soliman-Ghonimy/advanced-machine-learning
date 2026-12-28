# ===================================================================
# ch09_experiments.py -- experiments of Chapter 9 (trees and ensembles), concrete data.
#  1. the 100 splits of Tables 5.1 and 6.1: tree, pruned tree, bagging, random forest,
#     AdaBoost, gradient boosting; strength (RMSE) and "30 MPa" (error)
#  2. depth of a tree: training and test error (100 splits)
#  3. one split: 500 bootstrap samples, first question and prediction of one mix
#  4. number of trees, out-of-bag error by specimens and by mixes, products of errors
#  5. AdaBoost with stumps and with depth 3; gradient boosting with three learning rates
#  6. importance of a feature of random numbers; ages beyond the training data
# All settings were fixed before the test errors were computed.  Writes ch09_results.json.
# ===================================================================
import json, os, sys, warnings
import numpy as np
from sklearn.ensemble import AdaBoostClassifier, BaggingClassifier, BaggingRegressor, GradientBoostingClassifier, GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
D = np.loadtxt(os.path.join(HERE, "..", "data", "concrete.csv"), delimiter=",", skiprows=1); X, y = D[:, :8], D[:, 8]; c = (y >= 30).astype(int)
mix = np.unique(D[:, :7], axis=0, return_inverse=True)[1].ravel(); rmse = lambda e: float(np.sqrt(np.mean(e ** 2))); res = {}
def split(s): p = np.random.default_rng(s).permutation(427); part = np.full(427, -1); part[p[107:]] = np.arange(320) % 5; return np.isin(mix, p[:107]), part[mix]
Tr, Tc = DecisionTreeRegressor, DecisionTreeClassifier; ALPHA = [0, .03, .1, .3, 1, 3, 10]
def models():
    return {"tree": Tr(random_state=0), "bagging": BaggingRegressor(Tr(), 200, random_state=0, n_jobs=-1), "forest": RandomForestRegressor(200, max_features=3, random_state=0, n_jobs=-1),
            "boosting": GradientBoostingRegressor(n_estimators=500, learning_rate=.1, max_depth=4, subsample=.5, random_state=0)}, \
           {"tree": Tc(random_state=0), "bagging": BaggingClassifier(Tc(), 200, random_state=0, n_jobs=-1), "forest": RandomForestClassifier(200, max_features=3, random_state=0, n_jobs=-1),
            "adaboost": AdaBoostClassifier(Tc(max_depth=1), n_estimators=200, random_state=0), "adaboost3": AdaBoostClassifier(Tc(max_depth=3), n_estimators=200, random_state=0), "boosting": GradientBoostingClassifier(n_estimators=500, learning_rate=.1, max_depth=4, subsample=.5, random_state=0)}
R, C, DEP, LEAF = {}, {}, [], []
for s in range(100):
    t, part = split(s); a, b = models()
    for M, y_, L, S in ((a, y, lambda p, q: rmse(p - q), R), (b, c, lambda p, q: float(np.mean(p != q)), C)):
        for k, m in M.items(): m.fit(X[~t], y_[~t]); S.setdefault(k, []).append([L(m.predict(X[~t]), y_[~t]), L(m.predict(X[t]), y_[t])])
    V = [sum(((Tr(ccp_alpha=al, random_state=0).fit(X[~t & (part != f)], y[~t & (part != f)]).predict(X[part == f]) - y[part == f]) ** 2).sum() for f in range(5)) for al in ALPHA]
    m = Tr(ccp_alpha=ALPHA[int(np.argmin(V))], random_state=0).fit(X[~t], y[~t]); R.setdefault("pruned", []).append([rmse(m.predict(X[~t]) - y[~t]), rmse(m.predict(X[t]) - y[t])]); LEAF.append([m.get_n_leaves(), a["tree"].get_n_leaves(), ALPHA[int(np.argmin(V))]])
    DEP.append([[rmse(m.predict(X[q]) - y[q]) for q in (~t, t)] for m in (Tr(max_depth=d, random_state=0).fit(X[~t], y[~t]) for d in range(1, 21))])
    if s % 25 == 0: print(s, {k: np.round(v[-1], 3).tolist() for k, v in list(R.items()) + list(C.items())}, flush=True)
res["rmse"] = {k: {"mean": np.mean(v, 0).tolist(), "max": np.max(v, 0).tolist(), "first": v[0], "all": [q[1] for q in v]} for k, v in R.items()}; res["error"] = {k: {"mean": np.mean(v, 0).tolist(), "first": v[0], "all": [q[1] for q in v]} for k, v in C.items()}
res["depth"] = np.mean(DEP, 0).tolist(); res["leaves"] = {"pruned": float(np.mean(LEAF, 0)[0]), "full": float(np.mean(LEAF, 0)[1])}; print({k: np.round(v["mean"], 3).tolist() for k, v in res["rmse"].items()}, {k: np.round(v["mean"], 4).tolist() for k, v in res["error"].items()}, res["leaves"], np.round(res["depth"], 2).tolist())
# ---- 3. instability ------------------------------------------------------------------------
t, part = split(0); A, a, B, b = X[~t], y[~t], X[t], y[t]; g = np.random.default_rng(0); Q, F = [], []
for _ in range(500): i = g.integers(len(A), size=len(A)); m = Tr(random_state=0).fit(A[i], c[~t][i] * 1.); Q.append([int(m.tree_.feature[0]), float(m.tree_.threshold[0])]); F.append(float(Tr(random_state=0).fit(A[i], a[i]).predict(B[:1])[0]))
q = np.array(Q); res["roots"] = {"age": float((q[:, 0] == 7).mean()), "cement": float((q[:, 0] == 0).mean()), "thresholds": sorted({"%.1f" % v for v in q[q[:, 0] == 7, 1]}), "one_mix": [float(np.mean(F)), float(np.std(F)), float(min(F)), float(max(F)), float(b[0])]}; print(res["roots"])
# ---- 4. number of trees; out of bag -----------------------------------------------------------
BS = [1, 2, 5, 10, 20, 50, 100, 200]; cur, prod, oob = {"bagging": [], "forest": []}, {"bagging": [], "forest": []}, []
for s in range(20):
    t, _ = split(s); A, a, B, b = X[~t], y[~t], X[t], y[t]; mA = mix[~t]; um = np.unique(mA)
    for k, mf in (("bagging", None), ("forest", 3)):
        g = np.random.default_rng(s); P = []; 
        for _ in range(200): i = g.integers(len(A), size=len(A)); P.append(Tr(max_features=mf, random_state=int(g.integers(1 << 30))).fit(A[i], a[i]).predict(B))
        P = np.array(P); cur[k].append([rmse(P[:n].mean(0) - b) for n in BS]); E = P - b; one = (E ** 2).mean(); allp = (E.mean(0) ** 2).mean(); prod[k].append([one, (200 * allp - one) / 199])
    g = np.random.default_rng(s); O = []
    for by in (0, 1):                        # out of bag: specimens, then whole mixes
        S, N = np.zeros(len(A)), np.zeros(len(A))
        for _ in range(200):
            w = np.bincount(g.integers(len(A), size=len(A)), minlength=len(A)) if by == 0 else np.bincount(g.choice(um, len(um)), minlength=427)[mA]
            i = np.repeat(np.arange(len(A)), w); o = w == 0; S[o] += Tr(max_features=3, random_state=int(g.integers(1 << 30))).fit(A[i], a[i]).predict(A[o]); N[o] += 1
        O.append(rmse(S / N - a))
    oob.append(O + [cur["forest"][-1][-1]])
res["trees"] = {"B": BS, **{k: np.mean(v, 0).tolist() for k, v in cur.items()}}; res["products"] = {k: np.mean(v, 0).tolist() for k, v in prod.items()}; res["oob"] = np.mean(oob, 0).tolist(); print(res["trees"], res["products"], res["oob"])
# ---- 5. boosting curves --------------------------------------------------------------------------
ada, gb = {1: [], 3: []}, {}
for s in range(20):
    t, _ = split(s)
    for d in ada: m = AdaBoostClassifier(Tc(max_depth=d), n_estimators=400, random_state=0).fit(X[~t], c[~t]); L = [[float((p != c[q]).mean()) for p in m.staged_predict(X[q])] for q in (~t, t)]; ada[d].append([v + [v[-1]] * (400 - len(v)) for v in L])
    for lr in (1, .1, .02): m = GradientBoostingRegressor(n_estimators=1000, learning_rate=lr, max_depth=4, random_state=0).fit(X[~t], y[~t]); gb.setdefault("%g" % lr, []).append([[rmse(p - y[q]) for p in m.staged_predict(X[q])] for q in (~t, t)])
res["ada"] = {str(k): np.mean(v, 0).tolist() for k, v in ada.items()}; res["gb"] = {k: np.mean(v, 0).tolist() for k, v in gb.items()}
for k, v in res["ada"].items(): print("ada", k, [(n, round(v[0][n - 1], 4), round(v[1][n - 1], 4)) for n in (1, 10, 50, 200, 400)])
for k, v in res["gb"].items(): print("gb", k, "best", int(np.argmin(v[1])) + 1, round(min(v[1]), 3), [(n, round(v[0][n - 1], 3), round(v[1][n - 1], 3)) for n in (10, 100, 500, 1000)])
# ---- 6. importance; extrapolation -----------------------------------------------------------------
I = []; names = "cement slag ash water plasticizer coarse fine age noise".split()
for s in range(20):
    t, _ = split(s); Z = np.c_[X, np.random.default_rng(s).normal(size=len(X))]; m = RandomForestRegressor(200, max_features=3, random_state=0, n_jobs=-1).fit(Z[~t], y[~t]); pi = permutation_importance(m, Z[t], y[t], n_repeats=5, random_state=0, scoring="neg_root_mean_squared_error"); I.append([m.feature_importances_, pi.importances_mean])
res["importance"] = {"names": names, "impurity": np.mean(I, 0)[0].tolist(), "permutation": np.mean(I, 0)[1].tolist()}; print({n: (round(u, 3), round(v, 2)) for n, u, v in zip(names, *np.mean(I, 0))})
young = X[:, 7] <= 28; late = X[:, 7] >= 90; one = lambda Q: np.c_[Q[:, :7], np.log(Q[:, 7]), np.ones(len(Q))]; w = np.linalg.lstsq(one(X[young]), y[young], rcond=None)[0]; m = RandomForestRegressor(500, max_features=3, random_state=0, n_jobs=-1).fit(X[young], y[young]); h = GradientBoostingRegressor(n_estimators=500, learning_rate=.1, max_depth=4, subsample=.5, random_state=0).fit(X[young], y[young])
P = {"forest": m.predict(X[late]), "boosting": h.predict(X[late]), "linear": one(X[late]) @ w}; res["late"] = {k: [rmse(v - y[late]), float((v - y[late]).mean())] for k, v in P.items()}; res["late"]["n"] = [int(young.sum()), int(late.sum()), float((P["forest"] < y[late]).mean())]; print(res["late"])
json.dump(res, open(os.path.join(HERE, "ch09_results.json"), "w"), indent=1)
