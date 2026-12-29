"""Chapter 24: an assistant that finds the clause but does not answer.  contract.txt (45 clauses), contract_questions.txt (50 questions with the right clause),
contract_absent.txt    python3 ch24_find.py"""
import collections, json, math, os, re
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, "../data/"); OUT = os.path.join(HERE, "ch24_results.json")
def save(k, v): r = json.load(open(OUT)) if os.path.exists(OUT) else {}; r[k] = v; json.dump(r, open(OUT, "w"), indent=1)
C = [l.split(" ", 1) for l in open(DATA + "contract.txt").read().splitlines()]; C = [t for _, t in C]; Q = [l.split("|") for l in open(DATA + "contract_questions.txt").read().splitlines()]; Y = np.array([int(a) - 1 for a, _ in Q]); Q = [q for _, q in Q]; NO = open(DATA + "contract_absent.txt").read().splitlines()
z = np.load(DATA + "contract_vectors.npz"); W = {w: i for i, w in enumerate(z["words"])}; E = z["vectors"].astype(float); E /= np.linalg.norm(E, axis=1)[:, None]          # GloVe, 300 numbers for each word of the three files
SMALL = set("the a an of is are be we us our you he him his it its i me my who whom how when what which where whose do does did done was were been that this these those to in at by for on and or but no not if may can shall must have has had it each from with after within again so as they them their there here will would than then any all before during until out up more most much many get".split())
def words(s): return [re.sub("(?<=[a-z]{3})(?<!s)s$", "", w) for w in re.findall("[a-z]+", s.lower()) if w not in SMALL]                # payments -> payment
unit = lambda X: X / np.linalg.norm(X, axis=-1, keepdims=True)
def mean(s): return unit(np.mean([E[W[w]] for w in re.findall("[a-z]+", s.lower()) if w not in SMALL], 0))


def common(T, q, k=1.2, b=.75):
    """BM25: a word counts much if few pieces hold it; the third copy of a word counts less than the first; long pieces get no profit"""
    D = [collections.Counter(words(t)) for t in T]; n = collections.Counter(w for c in D for w in c); l = np.array([sum(c.values()) for c in D]); l = l / l.mean(); f = lambda w: math.log(1 + (len(T) - n[w] + .5) / (n[w] + .5))
    return np.array([[sum(f(w) * c[w] * (k + 1) / (c[w] + k * (1 - b + b * a)) for w in set(words(s)) if w in c) for c, a in zip(D, l)] for s in q])


def angle(T, q, shared=False, past=None):
    """cosine of mean vectors.  shared: first take away what all pieces have in common, and what all questions have in common (the mean of the OTHER questions)"""
    A, B = np.array([mean(t) for t in T]), np.array([mean(s) for s in q])
    if shared: P = np.array([mean(s) for s in past or Q]); A = A - A.mean(0); B = B - (P.mean(0) if past else (P.sum(0) - B) / (len(P) - 1))
    return unit(B) @ unit(A).T


def places(S, Y): return np.array([1 + (s > s[y]).sum() + (0 if s[y] > 0 or s.min() < 0 else (s == s[y]).sum() - 1) for s, y in zip(S, Y)])          # no common word: last of all
KS = (1, 2, 3, 5, 10); recall = lambda p: [float((p <= k).mean()) for k in KS]


def room(n, budget=200):
    """the contract as one long text, cut into pieces of n words, each begins in the middle of the one before.  The best pieces are taken until 200 words are full.
    Counts the questions for which at least half of the right clause is in the context"""
    w = [(x, i) for i, c in enumerate(C) for x in c.split()]; cut = [list(range(a, min(a + n, len(w)))) for a in range(0, max(len(w) - n // 2, 1), n // 2)] if n else [[j for j, x in enumerate(w) if x[1] == i] for i in range(len(C))]
    S = angle([" ".join(w[j][0] for j in p) for p in cut], Q, True); own = collections.Counter(i for _, i in w); ok = 0; used = []
    for s, y in zip(S, Y):
        have = set()
        for k in np.argsort(-s):
            if len(have | set(cut[k])) > budget: break
            have |= set(cut[k])
        ok += sum(w[j][1] == y for j in have) >= own[y] / 2; used.append(len(have))
    return ok / len(Q), len(cut), float(np.mean(used))


if __name__ == "__main__":
    S = {"words": common(C, Q), "vectors": angle(C, Q), "shared": angle(C, Q, True)}; R = {k: dict(recall=recall(places(s, Y)), places=places(s, Y).tolist()) for k, s in S.items()}; T = {"words": common(C, NO), "vectors": angle(C, NO), "shared": angle(C, NO, True, Q)}
    for k in S: a, b = S[k].max(1), T[k].max(1); R[k]["top"] = [a.tolist(), b.tolist()]; R[k]["auc"] = float(((a[:, None] > b) + .5 * (a[:, None] == b)).mean()); print(k, R[k]["recall"], "top score: chance that a question WITH an answer has the higher one %.2f" % R[k]["auc"])
    R["no common word"] = int((S["words"][np.arange(50), Y] == 0).sum()); R["length"] = [len(C), sum(len(c.split()) for c in C)]; R["room"] = {str(n): room(n) for n in (0, 20, 50, 100, 200)}; print(R["no common word"], R["length"], R["room"])
    p = {k: np.array(R[k]["places"]) for k in S}; print("first five: only shared", ((p["shared"] <= 5) & (p["vectors"] > 5)).sum(), "only vectors", ((p["shared"] > 5) & (p["vectors"] <= 5)).sum(), "only words", ((p["shared"] > 5) & (p["words"] <= 5)).sum())
    for i in np.argsort(p["shared"]): print(p["words"][i], p["vectors"][i], p["shared"][i], Q[i], "| first:", C[S["shared"][i].argmax()].split(".")[0])
    print([(q, C[s.argmax()].split(".")[0], round(float(s.max()), 2)) for q, s in zip(NO, T["shared"])]); save("find", R)
