import numpy as np
import torch

def sgd(g, s, eta):                       # each rule returns the step
    return -eta * g

def momentum(g, s, eta, beta=0.9):
    s["v"] = beta * s.get("v", 0) + g
    return -eta * s["v"]

def adagrad(g, s, eta, eps=1e-8):
    s["r"] = s.get("r", 0) + g ** 2       # the sum only grows
    return -eta * g / (np.sqrt(s["r"]) + eps)

def rmsprop(g, s, eta, beta=0.9, eps=1e-8):
    s["r"] = beta * s.get("r", 0) + (1 - beta) * g ** 2
    return -eta * g / (np.sqrt(s["r"]) + eps)

def adam(g, s, eta, b1=0.9, b2=0.999, eps=1e-8):
    s["t"] = s.get("t", 0) + 1
    s["v"] = b1 * s.get("v", 0) + (1 - b1) * g
    s["r"] = b2 * s.get("r", 0) + (1 - b2) * g ** 2
    v = s["v"] / (1 - b1 ** s["t"])       # repair the zero start
    r = s["r"] / (1 - b2 ** s["t"])
    return -eta * v / (np.sqrt(r) + eps)

lam = np.array([1.0, 100.0])              # J = (w1^2 + 100 w2^2) / 2
start, O = np.array([10.0, 1.0]), torch.optim
rules = [(sgd, 0.0198, O.SGD, {}),
         (momentum, 0.0331, O.SGD, {"momentum": 0.9}),
         (adagrad, 1.0, O.Adagrad, {"eps": 1e-8}),
         (rmsprop, 0.1, O.RMSprop, {"alpha": 0.9}),
         (adam, 0.5, O.Adam, {})]
for rule, eta, library, options in rules:
    w, s, dist = start.copy(), {}, []
    W = torch.tensor(start, requires_grad=True)
    opt = library([W], lr=eta, **options)
    for t in range(200):
        w = w + rule(lam * w, s, eta)
        dist.append(np.linalg.norm(w))
        opt.zero_grad()
        (torch.tensor(lam) * W ** 2 / 2).sum().backward()
        opt.step()
    same = np.allclose(w, W.detach().numpy(), atol=1e-6)
    print("%-9s after 20 steps %.4f, 200 steps %.4f, PyTorch %s"
          % (rule.__name__, dist[19], dist[199], same))
