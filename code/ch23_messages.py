"""Chapter 23: a round of messages, the GCN, many rounds, and the colours of two trusses."""
import numpy as np
A = np.zeros((4, 4))
for i, j in ((0, 1), (0, 2), (1, 2), (2, 3)):
    A[i, j] = A[j, i] = 1
h = np.array([1., 2, 3, 6])
print("sum and update:", h + 0.5 * A @ h)

def gcn(A):                      # with edges to themselves
    B = A + np.eye(len(A)); d = B.sum(1)
    return B / np.sqrt(np.outer(d, d))
G = gcn(A)
print("GCN:", (G @ h).round(4))
print("eigenvalues:", np.linalg.eigvalsh(G).round(3))
print("8 rounds:", (np.linalg.matrix_power(G, 8) @ h).round(3))

# new numbers for the nodes: the same result in the new order
s = np.array([2, 0, 3, 1]); P = np.eye(4)[s]
new = gcn(P @ A @ P.T) @ (P @ h)
print("equal:", np.allclose(new, P @ (G @ h)))

# the two trusses: colours after each round
def colours(E, n=8, rounds=3):
    N = [[a + b - i for a, b in E if i in (a, b)] for i in range(n)]
    c = [0] * n
    for _ in range(rounds):
        seen = [tuple(sorted(c[j] for j in N[i])) for i in range(n)]
        c = [hash((c[i], seen[i])) for i in range(n)]
    return sorted(c)
stands = [(0,1),(0,2),(0,4),(1,2),(1,3),(2,4),(3,4),
          (3,6),(3,7),(4,5),(5,6),(5,7),(6,7)]
folds = [(0,2),(0,3),(0,5),(2,3),(2,5),(3,5),(1,4),
         (1,6),(1,7),(4,6),(4,7),(6,7),(0,1)]
print("same colours:", colours(stands) == colours(folds))
