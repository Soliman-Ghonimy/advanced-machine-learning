import gymnasium as gym
import numpy as np
import torch
from torch import nn
torch.manual_seed(0); rng = np.random.default_rng(0)
torch.set_num_threads(1)

def net(k):
    return nn.Sequential(nn.Linear(4, 64), nn.Tanh(), nn.Linear(64, 64),
                         nn.Tanh(), nn.Linear(64, k))
actor, critic = net(2), net(1)
both = [*actor.parameters(), *critic.parameters()]
opt = torch.optim.Adam(both, 1e-3)
env = gym.make("CartPole-v1")
x = env.reset(seed=0)[0]; n = 0
for k in range(8):
    S, lengths = [], []
    for t in range(2048):                      # act
        p = actor(torch.tensor(x)).softmax(0).detach().numpy()
        a = int(rng.random() < p[1])
        y, r, end, cut, _ = env.step(a)
        S.append((x, a, np.log(p[a]), r, y, end, end or cut))
        x, n = y, n + 1
        if end or cut:
            lengths.append(n); x = env.reset()[0]; n = 0
    X, A, L, R, Y, E, C = (torch.tensor(np.array(v)) for v in zip(*S))
    with torch.no_grad():                      # judge
        V, W = critic(X)[:, 0], critic(Y)[:, 0]
    d, z, adv = R + 0.99 * W * ~E - V, 0, torch.zeros(2048)
    for t in reversed(range(2048)):
        z = d[t] + 0.99 * 0.95 * z * ~C[t]; adv[t] = z
    goal = (adv + V).float()
    for j in torch.randperm(20480).view(-1, 64) % 2048:   # improve
        u = (adv[j] - adv[j].mean()) / adv[j].std()
        q = (actor(X[j]).log_softmax(1)[range(64), A[j]] - L[j]).exp()
        gain = torch.min(q * u, q.clamp(0.8, 1.2) * u).mean()
        loss = -gain + ((critic(X[j])[:, 0] - goal[j]) ** 2).mean() / 2
        opt.zero_grad(); loss.backward(); opt.step()
    m = np.mean(lengths)
    print("steps %5d: mean length %3.0f" % (2048 * (k + 1), m))
