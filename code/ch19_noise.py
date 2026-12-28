import torch
from torch import nn
torch.manual_seed(0)
T, N = 100, 4000
beta = torch.linspace(0.001, 0.12, T)
a = torch.cumprod(1 - beta, 0)              # share of the picture

def data(n):                                # two groups of cubes
    k = torch.rand(n, 1) < 0.3              # 30% weak concrete
    return torch.where(k, -1.5, 1.0) + 0.2 * torch.randn(n, 1)

net = nn.Sequential(nn.Linear(2, 64), nn.SiLU(), nn.Linear(64, 64),
                    nn.SiLU(), nn.Linear(64, 1))
eps = lambda x, t: net(torch.cat([x, t / T * 2 - 1], 1))
opt = torch.optim.Adam(net.parameters(), 2e-3)
for i in range(N):                          # TrainDiffusion
    x0, e = data(256), torch.randn(256, 1)
    t = torch.randint(T, (256, 1))
    xt = a[t].sqrt() * x0 + (1 - a[t]).sqrt() * e
    loss = ((e - eps(xt, t)) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step()

with torch.no_grad():                       # DrawDiffusion
    x = torch.randn(5000, 1)
    for t in range(T - 1, -1, -1):
        e = eps(x, torch.full_like(x, t))
        x = x - beta[t] / (1 - a[t]).sqrt() * e
        x = x / (1 - beta[t]).sqrt()
        if t > 0:
            x += beta[t].sqrt() * torch.randn_like(x)

for name, s in (("true ", data(5000)), ("drawn", x)):
    w = s < -0.25
    print(name, "weak %.2f  means %.2f %.2f  widths %.2f %.2f" % (
        w.float().mean(), s[w].mean(), s[~w].mean(),
        s[w].std(), s[~w].std()))
