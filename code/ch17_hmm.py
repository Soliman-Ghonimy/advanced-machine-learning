"""Chapter 17: hidden Markov model with two states and normal densities, trained by Baum and Welch on the yearly flow of the Nile at Aswan, 1871-1970."""
import csv, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
x = np.array([float(r[1]) for r in csv.reader(open(os.path.join(HERE, "../data/nile.csv"))) if r[0].isdigit()])

def density(x, mu, s): return np.exp(-(x[:, None] - mu) ** 2 / 2 / s ** 2) / s / np.sqrt(2 * np.pi)

def forward_backward(B, A, p):
    """B[t, k] = density of x_t in state k.  Scaled: alpha[t] sums to 1; the logs of the scales add up to ln p(x)."""
    T, K = B.shape; a, b, c = np.zeros((T, K)), np.ones((T, K)), np.zeros(T)
    for t in range(T): a[t] = (p if t == 0 else a[t - 1] @ A) * B[t]; c[t] = a[t].sum(); a[t] /= c[t]
    for t in range(T - 2, -1, -1): b[t] = A @ (B[t + 1] * b[t + 1]) / c[t + 1]
    return a, b, c

def viterbi(B, A, p):
    T, K = B.shape
    with np.errstate(divide="ignore"): lB, lA, v = np.log(B), np.log(A), np.log(p)
    v = v + lB[0]; back = np.zeros((T, K), int)
    for t in range(1, T): m = v[:, None] + lA; back[t] = m.argmax(0); v = m.max(0) + lB[t]
    z = [v.argmax()]
    for t in range(T - 1, 0, -1): z.append(back[t, z[-1]])
    return np.array(z[::-1])

def baum_welch(x, A, p, mu, s, rounds=300):
    L = []
    for _ in range(rounds):
        B = density(x, mu, s); a, b, c = forward_backward(B, A, p); L.append(np.log(c).sum())
        r = a * b; J = sum(np.outer(a[t], B[t + 1] * b[t + 1]) * A / c[t + 1] for t in range(len(x) - 1))
        p = r[0]; A = J / J.sum(1, keepdims=True); mu = r.T @ x / r.sum(0); s = np.sqrt((r * (x[:, None] - mu) ** 2).sum(0) / r.sum(0))
    return A, p, mu, s, np.array(L), r

if __name__ == "__main__":
    A, p, mu, s, L, r = baum_welch(x, np.array([[.9, .1], [.1, .9]]), np.array([.5, .5]), np.array([1100., 800.]), np.array([120., 120.]))
    z = viterbi(density(x, mu, s), A, p)
    print("means", mu.round(0), " standard deviations", s.round(0))
    print("stay in a state", np.diag(A).round(3))
    print("log-likelihood", L[[0, 1, 10, -1]].round(1))
    print("years of state 1:", 1871 + np.flatnonzero(z == 0)[0], "to", 1871 + np.flatnonzero(z == 0)[-1])
