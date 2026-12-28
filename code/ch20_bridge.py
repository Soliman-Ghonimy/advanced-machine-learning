import numpy as np
W, RP, N, g = 0, 1, 2, 0.95          # wait, repair, renew; discount
# model[state][action] = (reward, {next state: probability})
model = [{W: (0, {0: .8, 1: .2}), N: (-50, {0: 1})},      # good
         {W: (-1, {1: .7, 2: .3}), RP: (-12, {0: .9, 1: .1}),
          N: (-50, {0: 1})},                              # fair
         {W: (-4, {2: .6, 3: .4}), RP: (-30, {1: .8, 2: .2}),
          N: (-50, {0: 1})},                              # poor
         {N: (-120, {0: 1})}]                             # closed

V = np.zeros(4)                                       # ValueIteration
for k in range(300):
    Q = [{a: r + g * sum(p * V[t] for t, p in nxt.items())
          for a, (r, nxt) in acts.items()} for acts in model]
    V = np.array([max(q.values()) for q in Q])
print("V*    ", V.round(2), [max(q, key=q.get) for q in Q])

rng = np.random.default_rng(1)                        # QLearning
Q = [{a: 0.0 for a in acts} for acts in model]
n = [{a: 0 for a in acts} for acts in model]
s = 0
for year in range(100000):
    if rng.random() < 0.2:
        a = rng.choice(list(Q[s]))                    # explore
    else:
        a = max(Q[s], key=Q[s].get)
    r, nxt = model[s][a]                              # the world
    t = rng.choice(list(nxt), p=list(nxt.values()))
    n[s][a] += 1
    y = r + g * max(Q[t].values())                    # target
    Q[s][a] += (y - Q[s][a]) / n[s][a] ** 0.7
    s = t
print("learnt", np.round([max(q.values()) for q in Q], 2),
      [max(q, key=q.get) for q in Q])
