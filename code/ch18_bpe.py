"""Chapter 18: byte pair encoding on Vitruvius, and a GPT that reads the pieces.  Errors are given per LETTER, so they can be compared with ch18_gpt.py.
python3 ch18_bpe.py merges | gpt V        (NT = number of threads)"""
import collections, json, math, os, re, sys, time
import torch
import ch18_gpt as G
HERE = os.path.dirname(os.path.abspath(__file__)); TOK = os.path.join(HERE, "ch18_merges.json")


def merges(text, n):
    """start with the letters; n times join the pair of neighbours that is most frequent.  Works on the different words with their numbers;
    a space belongs to the word that follows, so no piece runs over the end of a word"""
    W = collections.Counter(re.findall(r" ?[^ \n]+|\n| ", text)); W = {tuple(w): c for w, c in W.items()}; M = []
    for _ in range(n):
        P = collections.Counter()
        for w, c in W.items():
            for p in zip(w, w[1:]): P[p] += c
        a, b = max(P, key=lambda p: (P[p], p)); M.append((a, b, P[a, b])); N = {}
        for w, c in W.items(): N[join(w, a, b)] = N.get(join(w, a, b), 0) + c
        W = N
    return M


def join(w, a, b):
    o, i = [], 0
    while i < len(w):
        if i + 1 < len(w) and w[i] == a and w[i + 1] == b: o.append(a + b); i += 2
        else: o.append(w[i]); i += 1
    return tuple(o)


def encode(text, M, memory={}):
    rank = {(a, b): i for i, (a, b, *_) in enumerate(M)}; out = []
    for w in re.findall(r" ?[^ \n]+|\n| ", text):
        k = (w, len(M))
        if k not in memory:
            t = tuple(w)
            while len(t) > 1:
                r = min((rank.get(p, 1e9), p) for p in zip(t, t[1:]))
                if r[0] == 1e9: break
                t = join(t, *r[1])
            memory[k] = t
        out += memory[k]
    return out


def table():
    M = merges(G.parts[0], 4000); json.dump(M, open(TOK, "w")); D = {}
    for V in (75, 128, 256, 512, 1024, 2048, 4000):
        m = M[:V - 75]; a, b = encode(G.parts[0], m), encode(G.parts[2], m); w = len(re.findall("[A-Za-z]+", G.parts[2])); ws = [encode(" " + x, m) for x in re.findall("[a-z]+", G.parts[2])]
        D[V] = dict(train=len(G.parts[0]) / len(a), test=len(G.parts[2]) / len(b), whole=sum(len(x) == 1 for x in ws) / len(ws), used=len(set(a))); print(V, D[V], flush=True)
    D["first"] = [[a, b, c] for a, b, c in M[:12]]; D["words"] = {w: {V: encode(" " + w, M[:V - 75]) for V in (256, 512, 2048, 4000)} for w in ("the", "water", "column", "proportion", "aqueduct", "contractor", "arbitration")}
    G.save("bpe", D); print(D["first"], D["words"])


def gpt(V, seeds=3, N=1500, drop=0.2):
    """fewer steps and more dropout than for the letters: with 4000 steps the validation error rises again after about 1000"""
    M = json.load(open(TOK))[:V - 75]; tok = sorted(set(G.chars) | {a + b for a, b, _ in M}); code = {t: i for i, t in enumerate(tok)}; assert len(tok) <= V
    T = [encode(p, M) for p in G.parts]; assert ["".join(t) for t in T] == G.parts; r = [len(p) / len(t) for p, t in zip(G.parts, T)]; print(V, r, flush=True)
    G.V = len(tok); G.train, G.val, G.test = (torch.tensor([code[t] for t in x]) for x in T); G.learn("tokens%d" % V, lambda: G.GPT(drop=drop), N=N, lr=3e-3, seeds=seeds); D = G.load("tokens%d" % V); D["letters per token"] = r
    for q in D["runs"]: q["test per letter"] = q["test"] / r[2]; q["val per letter"] = q["val"] / r[1]
    G.save("tokens%d" % V, D); print([q["test per letter"] for q in D["runs"]])


if __name__ == "__main__": table() if sys.argv[1] == "merges" else gpt(int(sys.argv[2]), int(os.environ.get("SEEDS", 3)))
