"""Chapter 20: a bridge that ages, value iteration, TD against Monte Carlo, Q-learning on the bridge and on the frozen lake.
Run: python3 ch20_experiments.py [bridge walk lake learn]      Results: ch20_results.json"""
import itertools, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "ch20_results.json")
def save(k, v): r = json.load(open(OUT)) if os.path.exists(OUT) else {}; r[k] = v; json.dump(r, open(OUT, "w"), indent=1)

# ---- the bridge: good, fair, poor, closed; wait, repair, renew; reward = - cost in units of 10,000; one step = one year ----------------------
G = 0.95; NO = -1e9                                                                                   # NO: this action is not allowed
P = np.zeros((4, 3, 4)); R = np.full((4, 3), NO)
P[0, 0] = [.8, .2, 0, 0]; P[1, 0] = [0, .7, .3, 0]; P[2, 0] = [0, 0, .6, .4]; R[:3, 0] = 0, -1, -4      # wait
P[1, 1] = [.9, .1, 0, 0]; P[2, 1] = [0, .8, .2, 0]; R[1:3, 1] = -12, -30                                # repair
P[:, 2, 0] = 1; R[:3, 2] = -50; R[3, 2] = -120                                                          # renew
P[0, 1, 0] = 1                                                                                         # never used
def value(pol, g=G): i = np.arange(4); return np.linalg.solve(np.eye(4) - g * P[i, pol], R[i, pol])
def iterate(g=G, tol=1e-6):
    V = np.zeros(4); L = [V]
    while True:
        N = (R + g * P @ V).max(1); L.append(N)
        if np.abs(N - V).max() < tol: return L
        V = N


def bridge():
    D = {"policies": {}}
    for p in itertools.product((0, 2), (0, 1, 2), (0, 1, 2)): D["policies"]["".join(map(str, p))] = value(np.array(p + (2,))).tolist()
    for q in ("000", "010", "011", "012", "001", "002"): print(q, np.round(D["policies"][q], 2))
    L = iterate(); V = L[-1]; Q = R + G * P @ V; D.update(iterates=[v.tolist() for v in L[:4]], steps=len(L) - 1, V=V.tolist(), Q=Q.tolist(), best=Q.argmax(1).tolist()); print(np.round(L[:4], 2), len(L) - 1, np.round(Q, 2), Q.argmax(1))
    D["myopic"] = R.argmax(1).tolist(); D["gamma"] = {}
    for g in (0, .5, .8, .9, .95, .99): V = iterate(g)[-1]; D["gamma"][str(g)] = (R + g * P @ V).argmax(1).tolist()
    print(D["gamma"]); save("bridge", D)


# ---- random walk with five places: TD(0) against Monte Carlo (after Sutton and Barto) ---------------------------------------------------------------
def walk():
    true = np.arange(1, 6) / 6; D = {}
    for kind, lrs in (("td", (.05, .1, .15)), ("mc", (.01, .02, .04))):
        for lr in lrs:
            E = np.zeros((500, 101))
            for run in range(500):
                g = np.random.default_rng(run); V = np.full(7, .5); V[0] = V[6] = 0; E[run, 0] = np.sqrt(np.mean((V[1:6] - true) ** 2))
                for ep in range(1, 101):
                    s = 3; S = [3]
                    while 0 < s < 6:
                        n = s + (1 if g.random() < .5 else -1); r = float(n == 6)
                        if kind == "td": V[s] += lr * (r + V[n] - V[s])
                        s = n; S.append(s)
                    if kind == "mc":
                        for s in S[:-1]: V[s] += lr * (r - V[s])
                    E[run, ep] = np.sqrt(np.mean((V[1:6] - true) ** 2))
            D[f"{kind}{lr}"] = E.mean(0).tolist(); print(kind, lr, E.mean(0)[[10, 25, 50, 100]].round(3), flush=True)
    save("walk", D)


# ---- frozen lake, 4 x 4, slippery: S start, H hole, G goal ----------------------------------------------------------------------------------------------
def lake_model():
    import gymnasium as gym
    M = gym.make("FrozenLake-v1", is_slippery=True).unwrapped.P; T = np.zeros((16, 4, 16)); r = np.zeros((16, 4)); end = np.zeros(16, bool)
    for s in range(16):
        for a in range(4):
            for p, n, w, d in M[s][a]: T[s, a, n] += p; r[s, a] += p * w; end[n] |= d
    return T, r, end
def success(T, r, end, pol, n=100):
    """exact probability to reach the goal within n steps"""
    x = np.zeros(16); x[0] = 1; ok = 0; i = np.arange(16); live = ~end
    for _ in range(n): ok += (x * live) @ r[i, pol]; x = (x * live) @ T[i, pol]
    return float(ok)


def lake(gl=.99):
    T, r, end = lake_model(); V = np.zeros(16); k = 0
    while True:
        N = (r + gl * T @ (V * ~end)).max(1) * ~end; k += 1
        if np.abs(N - V).max() < 1e-8: break
        V = N
    Q = r + gl * T @ (V * ~end); pol = Q.argmax(1); D = dict(V=V.tolist(), policy=pol.tolist(), steps=k, best=success(T, r, end, pol), random=float(np.mean([success(T, r, end, np.random.default_rng(s).integers(4, size=16)) for s in range(200)])))
    x = np.zeros(16); x[0] = 1; ok = 0
    for _ in range(100): ok += (x * ~end) @ r.mean(1); x = (x * ~end) @ T.mean(1)
    D["random"] = float(ok); print("best", D["best"], "random walk", ok, k, pol.reshape(4, 4), V.reshape(4, 4).round(3)); save("lake", D)


def qlake(T, r, end, seed, episodes, lr, eps, gl=.99, every=500):
    """eps, lr: functions of the share of the training that is done"""
    g = np.random.default_rng(seed); C = T.cumsum(2); Q = np.zeros((16, 4)); L = []; U = g.random; goals = 0
    for e in range(episodes):
        s = 0; h, w = lr(e / episodes), eps(e / episodes)
        for t in range(100):
            a = int(U() * 4) if U() < w else int(Q[s].argmax()); n = int(np.searchsorted(C[s, a], U())); n = min(n, 15); rew = float(n == 15)
            Q[s, a] += h * (rew + (0. if end[n] else gl * Q[n].max()) - Q[s, a]); s = n
            if end[s]: goals += rew; break
        if (e + 1) % every == 0: L.append(success(T, r, end, Q.argmax(1)))
    return L, Q, goals


def learn():
    T, r, end = lake_model(); D = {}
    S = {"greedy": (lambda u: .1, lambda u: 0.), "eps 0.1": (lambda u: .1, lambda u: .1), "eps 1": (lambda u: .1, lambda u: 1.), "decay": (lambda u: .1, lambda u: max(.05, 1 - u / .5 * .95)), "both decay": (lambda u: .2 * (1 - u) + .005, lambda u: max(.05, 1 - u / .5 * .95)), "rate 0.8": (lambda u: .8, lambda u: max(.05, 1 - u / .5 * .95))}
    for k, (lr, eps) in S.items():
        D[k] = []
        for seed in range(5): t = time.time(); L, Q, goals = qlake(T, r, end, seed, 20000, lr, eps); D[k].append(dict(curve=L, goals=goals, Q=Q.tolist())); print(k, seed, np.round(L[::5] + L[-3:], 2), goals, "%.0fs" % (time.time() - t), flush=True)
    save("learn", D)


# ---- Q-learning on the bridge: how many years does it need? ------------------------------------------------------------------------------------------------
def years():
    V = np.array(json.load(open(OUT))["bridge"]["V"]); A = [[0, 2], [0, 1, 2], [0, 1, 2], [2]]; D = {}; marks = [100, 300, 1000, 3000, 10000, 30000, 100000]; C = P.cumsum(2)
    for seed in range(20):
        g = np.random.default_rng(seed); U = g.random; Q = np.where(R > NO, 0., NO); n = np.zeros((4, 3)); s = 0; L = []
        for y in range(1, marks[-1] + 1):
            a = A[s][int(U() * len(A[s]))] if U() < .2 else int(Q[s].argmax()); m = min(int(np.searchsorted(C[s, a], U())), 3); n[s, a] += 1
            Q[s, a] += n[s, a] ** -.7 * (R[s, a] + G * Q[m].max() - Q[s, a]); s = m
            if y in marks: p = Q.argmax(1); L.append([p.tolist(), float(V[0] - value(p)[0]), float(np.abs(Q.max(1) - V).max())])
        D[seed] = L
    for i, y in enumerate(marks): print(y, "optimal policy in", sum(D[s][i][0] == [0, 1, 1, 2] for s in D), "of 20; loss", round(np.mean([D[s][i][1] for s in D]), 2), "error of V", round(np.mean([D[s][i][2] for s in D]), 2))
    save("years", dict(marks=marks, runs=D))


if __name__ == "__main__":
    for f in sys.argv[1:] or ["bridge", "walk", "lake", "learn", "years"]: globals()[f]()
