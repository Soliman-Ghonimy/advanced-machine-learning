"""Builds the notebook of Chapter 21.  Run: python3 tools/make_ch21.py ; jupyter nbconvert --execute --inplace notebooks/ch21_*.ipynb"""
from lab import M, C, code, head, write
T = "Deep Q-Networks"
cells = [
head(21, T, "All parts take about five minutes without a GPU. The library Gymnasium (Towers and others, 2024, MIT licence) brings CartPole; Colab has it already. Parts 2, 3 and 6 are single runs: with another seed you will see other numbers, sometimes very different ones. This is a part of the lesson."),
C("""import copy, math, time
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import torch
from torch import nn
torch.set_num_threads(1); np.set_printoptions(precision=3, suppress=True)"""),
M("""## 1. Two states run away (Section 21.2)
One parameter, two values: w and 2w. The right answer is 0. For which discount factor does the picture change? Then set
`both = True`, so that the program also sees the end (Exercise 21.8)."""),
C("""both = False
for g in (0.4, 0.6, 0.9):
    w = 1.0; L = [w]
    for _ in range(100):
        w += 0.1 * (g * 2 * w - w)                          # first state: value w, target g * 2w
        if both: w += 0.1 * (0 - 2 * w) * 2                 # second state: value 2w, target 0
        L.append(w)
    plt.semilogy(L, label="discount %.1f" % g); print(g, "after 100 updates: %.4f" % w)
plt.legend(); plt.xlabel("updates"); plt.show()"""),
M("""## 2. Break a Q-network on purpose, then repair it (Section 21.3)
CartPole, 12,000 steps for each of the four versions. Watch the *predicted* value: no return can be larger than 100."""),
C("""def dqn(env, k, n, steps, replay=True, target=True, double=False, copy_every=100, explore=5000, g=0.99, seed=0, look=1000):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); net = nn.Sequential(nn.Linear(n, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, k)); old = copy.deepcopy(net)
    o = torch.optim.Adam(net.parameters(), 5e-4); D = []; x = env.reset(seed=seed)[0]; first = torch.tensor(np.array(x), dtype=torch.float32); C = []; length = 0; done = [0]
    for t in range(steps):
        a = int(rng.integers(k)) if rng.random() < max(0.05, 1 - t / explore) else int(net(torch.tensor(np.array(x), dtype=torch.float32)).argmax())
        y, r, end, cut, _ = env.step(a); D.append((x, a, r, y, end)); x = y; length += 1
        if end or cut: x = env.reset()[0]; done.append(length); length = 0
        if t >= 500:
            B = [D[i] for i in rng.integers(len(D), size=64)] if replay else [D[-1]]
            X, A, R, Y, E = (torch.tensor(np.array(v), dtype=torch.int64 if j == 1 else torch.float32) for j, v in enumerate(zip(*B)))
            with torch.no_grad():
                judge = old if target else net; Z = judge(Y); v = Z.gather(1, net(Y).argmax(1, keepdim=True))[:, 0] if double else Z.max(1).values
            loss = ((R + g * (1 - E) * v - net(X).gather(1, A[:, None])[:, 0]) ** 2).mean(); o.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 10); o.step()
            if t % copy_every == 0: old.load_state_dict(net.state_dict())
        if (t + 1) % look == 0: C.append((t + 1, np.mean(done[-10:]), net(first).max().item()))
    return np.array(C), net
F, (a, b) = plt.subplots(1, 2, figsize=(8, 2.8))
for name, kw in (("neither", dict(replay=False, target=False)), ("replay only", dict(target=False)), ("target only", dict(replay=False)), ("both", {})):
    t = time.time(); c, _ = dqn(gym.make("CartPole-v1"), 2, 4, 12000, **kw); a.plot(c[:, 0], c[:, 1], label=name); b.semilogy(c[:, 0], np.maximum(c[:, 2], 1)); print("%-12s last ten episodes %5.0f, predicted value %12.1f   (%.0f s)" % (name, *c[-1, 1:], time.time() - t))
b.axhline(100, color="grey", ls=":"); a.legend(fontsize=8); a.set_ylabel("length, with exploration"); b.set_ylabel("predicted value"); plt.show()"""),
M("""## 3. How far can it see? (Section 21.3)
After k copies of the target network no value can be much larger than the bound. The third column is what the network predicts."""),
C("""for every in (100, 500, 2000):
    c, _ = dqn(gym.make("CartPole-v1"), 2, 4, 12000, copy_every=every); k = 11500 // every + 1
    print("copy every %4d steps: %3d copies, bound %5.1f, predicted %5.1f" % (every, k, (1 - 0.99 ** k) / 0.01, c[-1, 2]))"""),
M("""## 4. The program of the book (Python corner)
CartPole in forty lines."""),
C(code("ch21_dqn.py")),
M("""## 5. The maximum is an optimist (Section 21.4)
Every action is worth 0. The estimates have an error with standard deviation 1. One set chooses *and* judges, or a second set judges.
Compare with Exercise 21.10: replace the normal errors by `rng.uniform(-1, 1, ...)`."""),
C("""rng = np.random.default_rng(0)
for k in (2, 4, 10, 18):
    X, Y = rng.normal(size=(2, 100000, k)); print("%2d actions: one set %.2f, second set judges %.2f" % (k, X.max(1).mean(), Y[np.arange(100000), X.argmax(1)].mean()))"""),
M("""## 6. The pumps of the water tank (Section 21.6)
First your own rule: change the three limits. Then the six limits of the book: can you beat them? Then value iteration, which knows the model. Then double DQN, here with 30,000 hours in
place of the 100,000 of the book."""),
C("""USE = np.array([2, 2, 2, 2, 3, 5, 8, 10, 9, 8, 7, 7, 7, 6, 6, 6, 7, 9, 10, 9, 7, 5, 4, 3]) / 96                  # 1.5 tanks a day
PRICE = np.array([1] * 6 + [3] * 11 + [6] * 4 + [3] + [1] * 2, float); DRY = 50.                                  # change DRY for Exercise 21.12
class Tank:
    def reset(s, seed=None):
        if seed is not None: s.g = np.random.default_rng(seed)
        s.v, s.h, s.t = s.g.uniform(0.2, 1), int(s.g.integers(24)), 0; return s.see(), {}
    def see(s): return np.array([2 * s.v - 1, math.sin(2 * math.pi * s.h / 24), math.cos(2 * math.pi * s.h / 24)], "f4")
    def step(s, a):
        v = min(1, s.v + 0.1 * a) - USE[s.h] * max(0, 1 + 0.25 * s.g.normal()); s.dry = v < 0; s.cost = PRICE[s.h] * a + DRY * s.dry; s.v = max(0, v); s.h = (s.h + 1) % 24; s.t += 1
        return s.see(), -s.cost / 10, False, s.t >= 168, {}                                                        # a week is an interruption, not an end
def test(rule, days=300):
    e = Tank(); e.reset(seed=1); e.v, e.h = 0.5, 0; c = d = 0
    for t in range(24 * days): e.step(rule(e.v, e.h, e.see())); c += e.cost; d += e.dry
    return "cost of a day %.1f, dry hours in 100 days %.1f" % (c / days, 100 * d / days)
evening, day, night = 0.10, 0.50, 0.85
print("your rule:       ", test(lambda v, h, x: 2 * (v < {1: night, 3: day, 6: evening}[PRICE[h]])))
six = lambda h: .85 if h < 6 or h > 21 else 0 if h < 10 else .1 if h < 14 else .5 if h < 17 else .1                  # the six limits of the book
print("six limits:      ", test(lambda v, h, x: 2 * (v < six(h))))
z = np.array([-1.59, -0.97, -0.59, -0.28, 0, 0.28, 0.59, 0.97, 1.59]); lev = np.linspace(0, 1, 101); W = np.zeros((24, 101)); A = np.arange(3)      # nine equally likely errors
for it in range(60):
    for h in range(23, -1, -1):
        v = np.minimum(1, lev[:, None] + 0.1 * A)[:, :, None] - USE[h] * (1 + 0.25 * z); q = -(PRICE[h] * A + DRY * (v < 0).mean(2)) / 10 + 0.99 * np.interp(np.maximum(0, v), lev, W[(h + 1) % 24]).mean(2); W[h] = q.max(1)
        if it == 59: Pi = np.zeros((24, 101), int) if h == 23 else Pi; Pi[h] = q.argmax(1)
print("value iteration: ", test(lambda v, h, x: int(Pi[h, round(v * 100)])))
c, net = dqn(Tank(), 3, 3, 30000, double=True, explore=10000)
print("double DQN:      ", test(lambda v, h, x: int(net(torch.tensor(x)).argmax())))
plt.figure(figsize=(5, 2.6)); plt.imshow(Pi.T, origin="lower", aspect="auto", extent=(0, 24, 0, 100), cmap="Blues"); plt.xlabel("hour"); plt.ylabel("level (%)"); plt.title("pumps, best policy (dark: 2)", fontsize=9); plt.show()"""),
M("""## 7. Your turn
1. **Exercise 21.12.** Set `DRY` to 0 and to 5 in Part 6. What do the policies do?
2. In Part 2 give the version *both* five seeds. How far are the best and the worst run apart?
3. In `dqn` treat the end of a week as a terminal state: replace `end` by `end or cut` when the step is stored. How much more does a day cost?"""),
]
write(21, T, cells)
