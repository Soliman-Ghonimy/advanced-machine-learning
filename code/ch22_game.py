# ===================================================================
# ch22_game.py -- learning against an opponent who learns too (Section 22.8).
# The inspection game: the contractor follows the specification or saves
# material; the owner lets the layer pass or inspects it. The numbers are
# what the contractor gains and the owner loses (zero-sum, invented):
#              pass   inspect
#   follow       0       1
#   save         4      -2
# p: probability that the contractor saves; q: that the owner inspects.
# Both improve a softmax policy by its exact gradient, at the same time.
# Written: the two present policies, and their means over time.
# Also: each one plays the best answer to the mean of the other so far
# (fictitious play, Brown 1951).
# Adds the key "game" to ch22_results.json.
# ===================================================================
import json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); F = os.path.join(HERE, "ch22_results.json")
M = np.array([[0., 1.], [4., -2.]])
sig = lambda z: 1 / (1 + np.exp(-z))
gain = lambda p, q: (1 - p) * q * M[0, 1] + p * (1 - q) * M[1, 0] + p * q * M[1, 1]


def self_play(lr=.1, steps=6000, p=.5, q=.5):
    a, b = np.log(p / (1 - p)), np.log(q / (1 - q)); H = []
    for t in range(steps):
        p, q = sig(a), sig(b); H.append((p, q))
        a, b = a + lr * p * (1 - p) * (gain(1, q) - gain(0, q)), b - lr * q * (1 - q) * (gain(p, 1) - gain(p, 0))
    return np.array(H)


def fictitious(steps=6000):
    n, m, H = np.array([1., 0]), np.array([1., 0]), []                # counts of follow/save and of pass/inspect
    for t in range(steps): x, y = n / n.sum(), m / m.sum(); H.append((x[1], y[1])); n[(M @ y).argmax()] += 1; m[(x @ M).argmin()] += 1
    return np.array(H)


if __name__ == "__main__":
    P = self_play(); A = np.cumsum(P, 0) / np.arange(1, len(P) + 1)[:, None]; B = fictitious()
    worst = lambda p, q: (max(gain(0, q), gain(1, q)), min(gain(p, 0), gain(p, 1)))   # what a clever opponent makes of a fixed rule
    out = {"path": P[::10].round(5).tolist(), "mean": A[::10].round(5).tolist(), "fictitious": B[::10].round(5).tolist(), "range": [P[-2000:].min(0).tolist(), P[-2000:].max(0).tolist()],
           "end mean": A[-1].tolist(), "end fictitious": B[-1].tolist()}
    print("last 2,000 steps: p from %.3f to %.3f, q from %.3f to %.3f" % (P[-2000:, 0].min(), P[-2000:, 0].max(), P[-2000:, 1].min(), P[-2000:, 1].max()))
    print("means over time", A[[99, 999, 2999, 5999]].round(4).tolist(), " fictitious", B[[99, 999, 5999]].round(4).tolist(), " solution", (1 / 7, 4 / 7), "value", gain(1 / 7, 4 / 7)); print("against the best answer:", worst(*A[-1]))
    res = json.load(open(F)); res["game"] = out; json.dump(res, open(F, "w"), indent=1)
