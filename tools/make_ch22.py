"""Builds the notebook of Chapter 22.  Run: python3 tools/make_ch22.py ; jupyter nbconvert --execute --inplace notebooks/ch22_*.ipynb"""
from lab import M, C, code, head, write
T = "Policy Gradients and Actor-Critic"
cells = [
head(22, T, "All parts take about two minutes without a GPU. Part 4 uses CartPole from the library Gymnasium (Towers and others, 2024, MIT licence), which Colab has already. The building of Parts 5 to 7 is invented."),
C("""import math
import numpy as np
import matplotlib.pyplot as plt
import torch
from torch import nn
torch.set_num_threads(1); np.set_printoptions(precision=4, suppress=True)"""),
M("""## 1. The tunnel (Section 22.1)
Three sections look alike, and in the second one the drive is reversed. We play 4,000 games for each p and compare with the formula.
Where is the best p?"""),
C("""def games(p, n=4000, seed=0):
    g = np.random.default_rng(seed); s = np.zeros(n, int); steps = np.zeros(n); live = np.ones(n, bool)
    while live.any():
        right = g.random(n) < p; move = np.where(right, 1, -1) * np.where(s == 1, -1, 1); steps += live; s = np.where(live, np.maximum(s + move, 0), s); live = s < 3
    return -steps.mean()
for p in (0.1, 0.3, 0.5, 2 - 2 ** 0.5, 0.7, 0.9): print("p = %.3f: simulated %6.2f, formula %6.2f" % (p, games(p), -2 * (2 - p) / (p * (1 - p))))"""),
M("""## 2. A teacher who praises everything (Section 22.3)
Two actions with the rewards 10 and 11. How many runs end with the worse action? Then try the rewards 100 and 101, and 0 and 1."""),
C("""def teach(r, baseline, lr=0.1, steps=2000, runs=1000):
    g = np.random.default_rng(0); th = np.zeros(runs); b = None
    for t in range(steps):
        p = 1 / (1 + np.exp(-np.clip(th, -500, 500))); a = g.random(runs) < p; R = np.where(a, r[1], r[0]).astype(float); b = R if b is None else b + 0.1 * (R - b)
        th += lr * (R - (b if baseline else 0)) * (a - p)
    return "better action %.3f, trapped in the worse one %.3f" % ((p > 0.99).mean(), (p < 0.01).mean())
for r in ((10, 11), (0, 1)): print(r, "without:", teach(r, False)); print(r, "with:   ", teach(r, True))"""),
M("""## 3. Two formulas by hand (Sections 22.4 and 22.5)
The advantages of the example, and the clipped objective as a curve. On which side is it flat for a good action? And for a bad one?"""),
C("""def gae(delta, k):
    z, L = 0, []
    for d in delta[::-1]: z = d + k * z; L.insert(0, z)
    return np.array(L)
for lam in (0, 0.5, 1): print("lambda %.1f:" % lam, gae([0.04, 0.12, 0.2], 0.9 * lam))
x = np.linspace(0.4, 1.8, 200); plt.figure(figsize=(4.5, 2.6))
for A in (1, -1): plt.plot(x, np.minimum(x * A, np.clip(x, 0.8, 1.2) * A), label="advantage %+d" % A)
plt.xlabel("ratio new / old probability"); plt.legend(); plt.show()"""),
M("""## 4. The program of the book (Python corner)
PPO on CartPole. Then change `clamp(0.8, 1.2)` to `clamp(0, 100)`: ten passes without the clip. Run three seeds of each."""),
C(code("ch22_ppo.py")),
M("""## 5. Hold the building still (Section 22.7)
One mode of vibration, period 5 s, damping 1 %. First your own rule: change `k`, the strength of a damper. Then the exact rule."""),
C("""om, ze, dt, WIND = 2 * math.pi / 5, 0.01, 0.25, 2.0
M = np.array([[0, om, 0], [-om, -2 * ze * om, om], [0, 0, 0]]) * dt; E = np.eye(3); term = np.eye(3)
for k in range(1, 25): term = term @ M / k; E = E + term                                  # exponential of a matrix: the motion of a quarter of a second
A, B = E[:2, :2], 0.25 * E[:2, 2:]; print("A =", A.tolist(), " B =", B.ravel())
def lqr(A, B, r=1.25):
    P = np.eye(2)
    for _ in range(3000): K = np.linalg.solve(r * np.eye(1) + B.T @ P @ B, B.T @ P @ A); P = np.eye(2) + A.T @ P @ (A - B @ K)
    return K
def test(rule, wind=WIND, n=200, steps=1200, seed=777):
    g = np.random.default_rng(seed); z = g.normal(size=(n, 2)); c = x = 0
    for t in range(steps):
        u = np.asarray(rule(z), float).reshape(n, 1)
        if t >= 200: c += np.mean((z ** 2).sum(1) + 1.25 * u[:, 0] ** 2) / (steps - 200); x += np.mean(z[:, 0] ** 2) / (steps - 200)
        z = z @ A.T + (u + wind * g.normal(size=(n, 1))) @ B.T
    return "cost %.3f, sway %.1f cm" % (c, 10 * x ** 0.5)
K = lqr(A, B); print("exact rule: K =", K)
k = 1.15
print("no control:  ", test(lambda z: 0 * z[:, 0])); print("your damper: ", test(lambda z: -k * z[:, 1])); print("exact rule:  ", test(lambda z: -z @ K.T))"""),
M("""## 6. PPO in the wind (Section 22.7)
The same program as in Part 4, for a force in place of two buttons, with 8 buildings at a time and 50,000 decisions. Look at the force
for large speeds. Then test both rules in a storm, with a wind three times as strong."""),
C("""torch.manual_seed(0); rng = np.random.default_rng(0)
net = lambda: nn.Sequential(nn.Linear(2, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))
actor, critic, s = net(), net(), nn.Parameter(torch.zeros(1))
with torch.no_grad(): actor[-1].weight *= 0.01
P = [*actor.parameters(), *critic.parameters(), s]; opt = torch.optim.Adam(P, 1e-3); T_ = lambda v: torch.tensor(np.asarray(v), dtype=torch.float32)
z = rng.normal(size=(8, 2))
for k in range(49):
    X, U, R, Y, C_ = [], [], [], [], []
    for t in range(128):
        with torch.no_grad(): u = (actor(T_(z)) + s.exp() * torch.randn(8, 1)).numpy()
        y = z @ A.T + (u + WIND * rng.normal(size=(8, 1))) @ B.T; cut = rng.random(8) < 1 / 200
        X.append(z); U.append(u); R.append(-((z ** 2).sum(1) + 1.25 * u[:, 0] ** 2) / 10); Y.append(y); C_.append(cut); z = np.where(cut[:, None], rng.normal(size=(8, 2)), y)
    X, U, R, Y, C_ = map(T_, (np.array(X), np.array(U), np.array(R), np.array(Y), np.array(C_)))
    logp = lambda x, u: (-((u - actor(x)) / s.exp()) ** 2 / 2 - s)[..., 0]
    with torch.no_grad():
        V, W, L = critic(X)[..., 0], critic(Y)[..., 0], logp(X, U); d = R + 0.99 * W - V; adv = torch.zeros_like(d); a = 0
        for t in reversed(range(128)): a = d[t] + 0.99 * 0.95 * a * (1 - C_[t]); adv[t] = a
    x, u, l, v, goal = X.flatten(0, 1), U.flatten(0, 1), L.flatten(), adv.flatten(), (adv + V).flatten()
    for _ in range(10):
        for j in torch.randperm(1024).split(64):
            w = (v[j] - v[j].mean()) / v[j].std(); q = (logp(x[j], u[j]) - l[j]).exp()
            loss = -torch.min(q * w, q.clamp(0.8, 1.2) * w).mean() + ((critic(x[j])[:, 0] - goal[j]) ** 2).mean() / 2; opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(P, 0.5); opt.step()
def ppo(z):
    with torch.no_grad(): return actor(T_(z)).numpy()
print("PPO:               ", test(ppo)); print("exact rule:        ", test(lambda z: -z @ K.T)); print("PPO in a storm:    ", test(ppo, 3 * WIND)); print("exact in a storm:  ", test(lambda z: -z @ K.T, 3 * WIND))
y = np.linspace(-3, 3, 61); plt.figure(figsize=(4.5, 2.6)); plt.plot(y, ppo(np.c_[0 * y, y])[:, 0], label="PPO"); plt.plot(y, -K[0, 1] * y, label="exact"); plt.xlabel("speed y"); plt.ylabel("force"); plt.legend(); plt.show()"""),
M("""## 7. Learn the world instead (Section 22.8)
Push at random for `n` decisions, find the six numbers by least squares, compute the exact rule for the learned model. For
**Exercise 22.12** set `push = 4`."""),
C("""def learn(n, seed, push=1):
    g = np.random.default_rng(seed); z = g.normal(size=2); X, Y = [], []
    for t in range(n): u = push * g.normal(); y = A @ z + B[:, 0] * (u + WIND * g.normal()); X.append([*z, u]); Y.append(y); z = y
    W = np.linalg.lstsq(np.array(X), np.array(Y), rcond=None)[0].T; return W[:, :2], W[:, 2:]
def cost(K):                                                                              # exact mean cost in the long run
    F = A - B @ K
    if abs(np.linalg.eigvals(F)).max() >= 1: return np.inf
    S = np.linalg.solve(np.eye(4) - np.kron(F, F), (WIND ** 2 * B @ B.T).ravel()).reshape(2, 2); return np.trace(S) + 1.25 * (K @ S @ K.T)[0, 0]
push = 1
for n in (10, 20, 50, 100, 400):
    c = [cost(lqr(*learn(n, s, push))) / cost(K) for s in range(100)]; print("%3d decisions (%5.1f s): median %.3f, worst tenth %.3f times the best cost" % (n, n / 4, np.median(c), np.percentile(c, 90)))"""),
M("""## 8. An opponent who learns too (Section 22.8)
The contractor saves with probability p, the owner inspects with probability q. Both follow their own gradient. The present policies turn in
circles; look at the means over time. Then change the penalty -2 to -4 (**Exercise 22.13**)."""),
C("""G = np.array([[0., 1.], [4., -2.]])                                                      # rows: follow, save; columns: pass, inspect
gain = lambda p, q: np.array([1 - p, p]) @ G @ np.array([1 - q, q]); sig = lambda z: 1 / (1 + np.exp(-z)); a = b = 0.0; H = []
for t in range(6000):
    p, q = sig(a), sig(b); H.append((p, q)); a, b = a + 0.1 * p * (1 - p) * (gain(1, q) - gain(0, q)), b - 0.1 * q * (1 - q) * (gain(p, 1) - gain(p, 0))
H = np.array(H); print("present:", H[-1], " mean over time:", H.mean(0)); den = G[0, 0] - G[0, 1] - G[1, 0] + G[1, 1]
print("equilibrium:", (G[0, 0] - G[0, 1]) / den, (G[0, 0] - G[1, 0]) / den)
plt.figure(figsize=(3.2, 2.8)); plt.plot(H[:1500, 0], H[:1500, 1], lw=0.8); plt.plot(*H.mean(0), "*", ms=11); plt.xlabel("saves, p"); plt.ylabel("inspects, q"); plt.show()"""),
M("""## 9. Your turn
1. **Exercise 22.12.** Set `push = 4` in Part 7. By how much does the extra cost fall for 50 decisions?
2. In Part 6 start the buildings with three times as large a motion (`3 * rng.normal`). Does PPO now survive the storm?
3. In Part 5 give the force a limit: `np.clip(..., -0.5, 0.5)`. Is the exact rule still the best? Try a damper with another `k`."""),
]
write(22, T, cells)
