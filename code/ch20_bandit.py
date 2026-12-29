# ===================================================================
# ch20_bandit.py -- one state, five actions (Section 20.4).
# A road authority can seal cracks with one of five products. After a
# winter a seal is tight (reward 1) or not (0). The chances are unknown
# to the agent. 2,000 authorities, 2,000 seals each, one after the other.
#   greedy    : always the best mean so far (every product once at first)
#   trial 50  : every product 50 times, then the best one for ever
#   eps 0.1   : a random product with probability 0.1
#   falling   : the same with probability min(1, 50 / t)
#   ucb       : mean + sqrt(2 ln t / n); ucb half: half of this addition
# Regret: how many tight seals fewer than with the best product from the
# beginning, computed with the true chances.
# Adds the key "bandit" to ch20_results.json. All numbers are invented.
# ===================================================================
import json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); F = os.path.join(HERE, "ch20_results.json")
CHANCE = np.array([.60, .70, .75, .80, .65]); K, N, T = 5, 2000, 2000


def play(rule, seed=0):
    g = np.random.default_rng(seed); i = np.arange(N); S, n = np.zeros((N, K)), np.zeros((N, K)); A = np.zeros((T, N), int)
    for t in range(1, T + 1):
        if t <= K: a = np.full(N, t - 1)                                  # every product once
        else:
            Q = S / n + 1e-9 * g.random((N, K))                           # equal means: by chance
            if rule == "trial 50": a = np.full(N, (t - 1) % K) if t <= 50 * K else (best if t > 50 * K + 1 else Q.argmax(1)); best = a
            elif rule[:3] == "ucb": a = (Q + (1 if rule == "ucb" else .5) * np.sqrt(2 * np.log(t) / n)).argmax(1)
            else:
                e = {"greedy": 0, "eps 0.1": .1, "falling": min(1, 50 / t)}[rule]; a = np.where(g.random(N) < e, g.integers(0, K, N), Q.argmax(1))
        S[i, a] += g.random(N) < CHANCE[a]; n[i, a] += 1; A[t - 1] = a
    return A


RULES = ("greedy", "trial 50", "eps 0.1", "falling", "ucb", "ucb half")
if __name__ == "__main__":
    out = {}
    for r in RULES:
        A = play(r); G = np.cumsum(CHANCE.max() - CHANCE[A], 0); R = G[-1]
        out[r] = {"regret": np.mean(G, 1)[[99, 249, 499, 999, 1999]].tolist(), "worst twentieth": float(np.percentile(R, 95)), "best share end": float((A[-1] == CHANCE.argmax()).mean()),
                  "curve": np.mean(G, 1)[9::10].round(4).tolist(), "share": (A == CHANCE.argmax()).mean(1).reshape(-1, 10).mean(1).round(4).tolist()}
        print("%-9s regret %s  worst twentieth %5.1f  best product at the end %.3f" % (r, np.round(out[r]["regret"], 1), out[r]["worst twentieth"], out[r]["best share end"]))
    res = json.load(open(F)); res["bandit"] = out; json.dump(res, open(F, "w"), indent=1)
