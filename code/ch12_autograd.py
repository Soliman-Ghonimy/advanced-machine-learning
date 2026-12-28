import math

class Value:                               # a number that remembers
    def __init__(self, data, parents=(), local=()):
        self.data, self.grad = data, 0.0
        self.parents, self.local = parents, local

    def __add__(self, o):
        return Value(self.data + o.data, (self, o), (1.0, 1.0))

    def __mul__(self, o):
        return Value(self.data * o.data, (self, o),
                     (o.data, self.data))

    def sigmoid(self):
        s = 1 / (1 + math.exp(-self.data))
        return Value(s, (self,), (s * (1 - s),))

    def backward(self):
        order, seen = [], set()
        def visit(v):                      # parents before children
            if v not in seen:
                seen.add(v)
                for p in v.parents:
                    visit(p)
                order.append(v)
        visit(self)
        self.grad = 1.0
        for v in reversed(order):          # from the end to the start
            for p, d in zip(v.parents, v.local):
                p.grad += v.grad * d       # add over all paths

x1, x2, minus_y = Value(1.0), Value(2.0), Value(-1.0) # target 1
W = [[Value(0.5), Value(-1.0)], [Value(0.25), Value(0.5)]]
v = [Value(1.0), Value(-2.0)]
h = [(x1 * W[0][j] + x2 * W[1][j]).sigmoid() for j in (0, 1)]
e = h[0] * v[0] + h[1] * v[1] + minus_y    # prediction - target
E = Value(0.5) * e * e
E.backward()
print("E = %.4f" % E.data)
print("dE/dv", [round(w.grad, 4) for w in v])
print("dE/dW", [[round(w.grad, 4) for w in row] for row in W])
