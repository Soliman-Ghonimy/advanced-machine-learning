import numpy as np

rng = np.random.default_rng(5)            # 20 containers, 20 places
xy = np.array([(20 * (k % 5), 20 * (k // 5)) for k in range(20)])
D = np.abs(xy[:, None] - xy[None]).sum(2)  # metres, along the axes
F = rng.integers(1, 21, (20, 20)) * (rng.random((20, 20)) < 0.35)
F = np.triu(F, 1) + np.triu(F, 1).T       # trips per day

def cost(p):                              # container i on place p[i]
    return (F * D[np.ix_(p, p)]).sum() / 2

def anneal(T0, T1, steps, rng):
    p = rng.permutation(20)
    c = best = cost(p)
    for t in range(steps):
        T = T0 * (T1 / T0) ** (t / steps) # slow cooling
        i, j = rng.choice(20, 2, replace=False)
        q = p.copy()
        q[i], q[j] = p[j], p[i]           # try an exchange
        d = cost(q) - c
        if d <= 0 or rng.random() < np.exp(-d / T):
            p, c = q, c + d
        best = min(best, c)
    return best

rng = np.random.default_rng(1)
chance = [cost(rng.permutation(20)) for _ in range(1000)]
print("random layouts, mean %.0f" % np.mean(chance))
for T0, T1 in ((1e-9, 1e-9), (500, 100)):
    r = [anneal(T0, T1, 5000, rng) for _ in range(20)]
    print("T from %g to %g: mean %.0f, best %.0f"
          % (T0, T1, np.mean(r), min(r)))
