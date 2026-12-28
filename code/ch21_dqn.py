import copy
import gymnasium as gym
import numpy as np
import torch
from torch import nn
torch.manual_seed(0); rng = np.random.default_rng(0)
torch.set_num_threads(1)

env = gym.make("CartPole-v1")               # 4 numbers, 2 actions
net = nn.Sequential(nn.Linear(4, 128), nn.ReLU(), nn.Linear(128, 128),
                    nn.ReLU(), nn.Linear(128, 2))
old = copy.deepcopy(net)                    # target network
opt = torch.optim.Adam(net.parameters(), 5e-4)
memory, lengths, n = [], [], 0
x = env.reset(seed=0)[0]
for t in range(25000):
    eps = max(0.05, 1 - t / 8000)           # explore less and less
    if rng.random() < eps:
        a = int(rng.integers(2))
    else:
        a = int(net(torch.tensor(x)).argmax())
    y, r, end, cut, _ = env.step(a)
    memory.append((x, a, r, y, end))        # replay memory
    x, n = y, n + 1
    if end or cut:
        lengths.append(n); n = 0
        x = env.reset()[0]
    if t < 1000:
        continue
    pick = [memory[i] for i in rng.integers(len(memory), size=64)]
    X, A, R, Y, E = (torch.tensor(np.array(v)) for v in zip(*pick))
    with torch.no_grad():                   # the target is a constant
        best = old(Y).max(1).values
        target = (R + 0.99 * best * ~E).float()
    Q = net(X).gather(1, A[:, None])[:, 0]
    loss = ((target - Q) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    if t % 100 == 0:
        old.load_state_dict(net.state_dict())

print("weights:", sum(p.numel() for p in net.parameters()))
print("episodes:", len(lengths))
print("first 20: mean length %.0f" % np.mean(lengths[:20]))
print("last 20:  mean length %.0f" % np.mean(lengths[-20:]))
