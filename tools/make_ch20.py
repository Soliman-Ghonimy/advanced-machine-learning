"""Builds the notebook of Chapter 20.  Run: python3 tools/make_ch20.py ; jupyter nbconvert --execute --inplace notebooks/ch20_*.ipynb"""
from lab import M, C, code, head, write
T = "Markov Decision Processes and Q-Learning"
cells = [
head(20, T, "All parts take less than two minutes. Part 5 uses the library Gymnasium (Towers and others, 2024, MIT licence), which Colab has already."),
C("""import numpy as np
import matplotlib.pyplot as plt
np.set_printoptions(precision=2, suppress=True)
NO = -1e9; names = ["good", "fair", "poor", "closed"]; acts = ["wait", "repair", "renew"]          # NO: this action is not allowed
P = np.zeros((4, 3, 4)); R = np.full((4, 3), NO)
P[0, 0] = [.8, .2, 0, 0]; P[1, 0] = [0, .7, .3, 0]; P[2, 0] = [0, 0, .6, .4]; R[:3, 0] = 0, -1, -4    # wait
P[1, 1] = [.9, .1, 0, 0]; P[2, 1] = [0, .8, .2, 0]; R[1:3, 1] = -12, -30                              # repair
P[:, 2, 0] = 1; R[:3, 2] = -50; R[3, 2] = -120; P[0, 1, 0] = 1                                        # renew (the last entry is never used)
print("rows sum to one:", np.allclose(P.sum(2)[R > NO], 1))"""),
M("""## 1. The value of a policy (Section 20.2)
One line of linear algebra. Then the same number by brute force: 2,000 lives of a bridge, 200 years each. Try a policy of your own."""),
C("""def value(pol, g=0.95): i = np.arange(4); return np.linalg.solve(np.eye(4) - g * P[i, pol], R[i, pol])
for pol in ([0, 0, 0, 2], [0, 1, 1, 2], [0, 0, 2, 2]): print([acts[a] for a in pol], value(pol))
def lives(pol, start=0, n=2000, years=200, g=0.95, seed=0):
    rng = np.random.default_rng(seed); s = np.full(n, start); G = np.zeros(n); pol = np.array(pol); C_ = P.cumsum(2)
    for t in range(years): a = pol[s]; G += g ** t * R[s, a]; s = np.minimum((rng.random(n)[:, None] > C_[s, a]).sum(1), 3)
    return G
G = lives([0, 1, 1, 2]); print("simulated: %.2f +- %.2f" % (G.mean(), 2 * G.std() / len(G) ** 0.5))
plt.figure(figsize=(4, 2.2)); plt.hist(G, 40); plt.xlabel("return of one bridge"); plt.show()"""),
M("""## 2. Look one year further (Section 20.3)
Each step of value iteration adds one year to the plan. In which step does the bridge in the state *fair* start to be repaired?"""),
C("""V = np.zeros(4)
for k in range(1, 9): Q = R + 0.95 * P @ V; V = Q.max(1); print("%d years to go:" % k, V, [acts[a] for a in Q.argmax(1)])"""),
M("""## 3. Plan and learn (Python corner)
The program of the book. Change the 100,000 years to 300. How often is the policy wrong? Try ten seeds."""),
C(code("ch20_bridge.py")),
M("""## 4. The discount factor (Exercise 20.12)
Add the values that you want to test."""),
C("""def best(g, P=P):
    V = np.zeros(4)
    for _ in range(3000): V = (R + g * P @ V).max(1)
    return (R + g * P @ V).argmax(1)
for g in (0, 0.5, 0.95): print(g, [acts[a] for a in best(g)])
for p in (0.03, 0.05, 0.08, 0.30):                                                            # how sure must we be about the decay?
    P2 = P.copy(); P2[1, 0] = [0, 1 - p, p, 0]; print("fair becomes poor with probability %.2f: %s at fair" % (p, acts[best(0.95, P2)[1]]))"""),
M("""## 5. Across the frozen lake (Section 20.5)
Q-learning, 10,000 episodes. We know the model, so we can compute the exact chance of success of every learned policy. Compare no
exploration, much exploration and a learning rate that is too large. The curves are single runs: change `seed` before you trust them."""),
C("""import gymnasium as gym
model = gym.make("FrozenLake-v1", is_slippery=True).unwrapped.P; T_ = np.zeros((16, 4, 16)); r_ = np.zeros((16, 4)); end = np.zeros(16, bool)
for s in range(16):
    for a in range(4):
        for p, n, w, d in model[s][a]: T_[s, a, n] += p; r_[s, a] += p * w; end[n] |= d
def success(pol, n=100):
    x = np.eye(16)[0]; ok = 0; i = np.arange(16)
    for _ in range(n): x = x * ~end; ok += x @ r_[i, pol]; x = x @ T_[i, pol]
    return ok
V = np.zeros(16)
for _ in range(2000): Qs = r_ + 0.99 * T_ @ (V * ~end); V = Qs.max(1) * ~end
print("best policy: %.3f" % success(Qs.argmax(1))); print(np.array(list("<v>^"))[Qs.argmax(1)].reshape(4, 4))
def qlearning(eps, lr, episodes=10000, seed=0, g=0.99):
    rng = np.random.default_rng(seed); C_ = T_.cumsum(2); Q = np.zeros((16, 4)); L = []
    for e in range(episodes):
        s = 0; w, h = eps(e / episodes), lr(e / episodes)
        for t in range(100):
            a = int(rng.random() * 4) if rng.random() < w else int(Q[s].argmax()); n = min(int(np.searchsorted(C_[s, a], rng.random())), 15)
            Q[s, a] += h * (float(n == 15) + (0 if end[n] else g * Q[n].max()) - Q[s, a]); s = n
            if end[s]: break
        if (e + 1) % 250 == 0: L.append(success(Q.argmax(1)))
    return L
plt.figure(figsize=(5, 2.8))
for name, eps, lr in (("no exploration", lambda u: 0, lambda u: 0.1), ("always random", lambda u: 1, lambda u: 0.1), ("both fall", lambda u: max(0.05, 1 - 1.9 * u), lambda u: 0.2 * (1 - u) + 0.005), ("rate 0.8", lambda u: max(0.05, 1 - 1.9 * u), lambda u: 0.8)):
    L = qlearning(eps, lr); plt.plot(np.arange(1, 41) / 4, L, label=name); print("%-15s %.2f" % (name, np.mean(L[-10:])))
plt.xlabel("episodes (thousands)"); plt.ylabel("success"); plt.legend(fontsize=8); plt.show()"""),
M("""## 6. One step or the whole way? (Section 20.4)
The random walk with five places: TD learning against Monte Carlo, mean of 100 runs."""),
C("""true = np.arange(1, 6) / 6
def walk(kind, lr, runs=100, episodes=100):
    E = np.zeros(episodes)
    for run in range(runs):
        rng = np.random.default_rng(run); V = np.full(7, 0.5); V[0] = V[6] = 0
        for ep in range(episodes):
            s = 3; S = [3]
            while 0 < s < 6:
                n = s + (1 if rng.random() < 0.5 else -1); r = float(n == 6)
                if kind == "TD": V[s] += lr * (r + V[n] - V[s])
                s = n; S.append(s)
            if kind == "MC":
                for s in S[:-1]: V[s] += lr * (r - V[s])
            E[ep] += np.sqrt(np.mean((V[1:6] - true) ** 2)) / runs
    return E
plt.figure(figsize=(4.5, 2.6))
for k, lr in (("TD", 0.05), ("TD", 0.15), ("MC", 0.02), ("MC", 0.04)): e = walk(k, lr); plt.plot(e, label="%s %.2f" % (k, lr)); print(k, lr, "%.3f" % e[-1])
plt.xlabel("episodes"); plt.ylabel("error"); plt.legend(fontsize=8); plt.show()"""),
M("""## 7. One state: use or try? (Section 20.4)
Five products, 500 road authorities, 2,000 seals each. Change the chances, the length and the rules. Which rule loses the fewest seals after 200?
And after 20,000 (about half a minute)?"""),
C("""chance = np.array([0.60, 0.70, 0.75, 0.80, 0.65])
def seals(rule, T=2000, N=500, seed=0):
    g = np.random.default_rng(seed); i = np.arange(N); K = len(chance); S, n = np.zeros((N, K)), np.zeros((N, K)); lost = np.zeros(N)
    for t in range(1, T + 1):
        a = np.full(N, t - 1) if t <= K else rule(S / n + 1e-9 * g.random((N, K)), n, t, g)
        S[i, a] += g.random(N) < chance[a]; n[i, a] += 1; lost += chance.max() - chance[a]
    return lost
def greedy(eps): return lambda Q, n, t, g: np.where(g.random(len(Q)) < eps(t), g.integers(0, Q.shape[1], len(Q)), Q.argmax(1))
def ucb(c): return lambda Q, n, t, g: (Q + c * np.sqrt(np.log(t) / n)).argmax(1)
for name, rule in (("best mean", greedy(lambda t: 0)), ("eps 0.1", greedy(lambda t: 0.1)), ("eps 50/t", greedy(lambda t: min(1, 50 / t))), ("UCB, c = 1.41", ucb(2 ** 0.5)), ("UCB, c = 0.71", ucb(0.5 ** 0.5))):
    L = seals(rule); print("%-14s lost %5.1f, worst twentieth %5.1f" % (name, L.mean(), np.percentile(L, 95)))"""),
M("""## 8. What the inspector sees (Section 20.1)
The probability that the deck is poor, year by year. `True`: he reports cracks. Try a series of clean reports."""),
C("""f, p = 0.8, 0.2
for cracks in (True, False, True, True):
    f, p = 0.7 * f, 0.3 * f + 0.6 * p; f, p = f / (f + p), p / (f + p)                       # one year without repair, the bridge is still open
    f, p = f * (0.3 if cracks else 0.7), p * (0.9 if cracks else 0.1); f, p = f / (f + p), p / (f + p)
    print("cracks" if cracks else "clean ", " poor with probability %.4f" % p)"""),
M("""## 9. Your turn
1. **Exercise 20.12.** For which discount factor does the bridge in the state *fair* begin to be repaired? Find it to two decimals.
2. **Exercise 20.8.** In Part 5 add -1 to every reward in `r_` and solve the lake again. Where do the arrows point now? (The number of `success` is then no longer a probability.)
3. Add a fourth open state between *fair* and *poor* to the bridge. Which numbers would you need from the inspection records?
4. **Exercise 20.15.** Write a rule for Part 7 that tries each product `n` times and then keeps the best. Which `n` is good for 2,000 seals?"""),
]
write(20, T, cells)
