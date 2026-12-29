"""Chapter 24: one choice teaches a reward; the best policy near the old one; four bits."""
import numpy as np
sig = lambda t: 1 / (1 + np.exp(-t))
# one choice teaches a reward (two features)
a, b, w = np.array([1., 2]), np.array([0., 5]), np.zeros(2)
P = sig(w @ (a - b))
w = w + 0.2 * (1 - P) * (a - b)             # one step on -ln P
print("weights", w, "P", sig(w @ (a - b)).round(4))

# the best policy that stays near the old one
def near(p0, r, beta):
    q = p0 * np.exp(r / beta)
    return q / q.sum(), beta * np.log(q.sum())
KL = lambda p, q: (p * np.log(p / q)).sum(-1)
p0, r = np.array([.6, .3, .1]), np.array([0., 1, 2])
p, J = near(p0, r, 1.0)
print(p.round(4), "value", J.round(4), "KL", KL(p, p0).round(4))

# no other policy is better: 100,000 random ones
Q = np.random.default_rng(0).dirichlet([1, 1, 1], 100000)
print("best of them", (Q @ r - KL(Q, p0)).max().round(4))

# a row of weights with four bits
v = np.array([.82, -.31, .07, -.55]); u = abs(v).max() / 7
print((v / u).round().astype(int), ((v / u).round() * u).round(3))
