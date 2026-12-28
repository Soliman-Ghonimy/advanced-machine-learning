"""Chapter 18: what word vectors know, and a search for clauses.  GloVe vectors with 50 numbers (Pennington, Socher and Manning, 2014).
Usage: python3 ch18_words.py glove-wiki-gigaword-50.gz      Results: ch18_words.json and ../data/words_small.npz (the words that the notebook needs)"""
import gzip, json, os, re, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); W, M = [], []
with gzip.open(sys.argv[1], "rt", encoding="utf8") as f:
    f.readline()
    for l in f: p = l.rstrip().split(" "); W.append(p[0]); M.append(np.array(p[1:], "f4"))
M = np.array(M); I = {w: i for i, w in enumerate(W)}; N = M / np.linalg.norm(M, axis=1)[:, None]; TOP = 100000                 # search among the 100,000 most frequent words
def near(v, k, ex=()): s = N[:TOP] @ (v / np.linalg.norm(v)); return [(W[j], float(s[j])) for j in np.argsort(-s) if W[j] not in ex][:k]
cos = lambda a, b: float(N[I[a]] @ N[I[b]]); R = {"near": {w: near(M[I[w]], 6, (w,)) for w in ("steel", "arbitration", "crane", "tension")}, "cos": {a + " " + b: cos(a, b) for a, b in (("increase", "decrease"), ("strong", "weak"), ("steel", "iron"))}, "king": near(N[I["king"]] - N[I["man"]] + N[I["woman"]], 3)}

CLAUSES = ["The Contractor shall give notice of a claim within 28 days after the event.","The Employer shall pay the certified amount within 56 days.","The Contractor may suspend the work if a payment is not received.","Exceptional weather gives an extension of time but no money.","The Engineer may order additional tests of the concrete.","The Contractor shall replace defective work at his own cost.","A dispute is settled by arbitration.","The advance is repaid by deductions from each certificate."]
QUESTIONS = [("We were not paid. Can we stop?",3),("How long do we have to tell the client that we want extra costs?",1),("Heavy rain stopped us for two weeks.",4),("Who must repair bad workmanship?",6),("The cubes failed. Can he check the strength again?",5),("We disagree with the owner. Who decides?",7),("When does the owner transfer the sum for March?",2),("How do we return the loan that we got at the start?",8)]

SMALL = set("the a an of is are be we us our you he his who how when does do did was were that this to in at by for on and or but no not if may can shall must have has it each from with after within again".split())
words = lambda s: [w for w in re.findall("[a-z]+", s.lower()) if w not in SMALL]
def mean(s): v = sum(N[I[w]] for w in words(s)); return v / np.linalg.norm(v)
rank, common = [], []
for q, a in QUESTIONS: s = [float(mean(q) @ mean(c)) for c in CLAUSES]; o = sorted(range(8), key=lambda i: -s[i]); rank.append(o.index(a - 1) + 1); common.append(len(set(words(q)) & set(words(CLAUSES[a - 1])))); print(q, "right clause", a, "place", rank[-1], "common words", common[-1])
R.update(rank=rank, common=common, price=float(mean("The Employer increases the price") @ mean("The Employer decreases the price")))
json.dump(R, open(os.path.join(HERE, "ch18_words.json"), "w"), indent=1); need = {w for t in CLAUSES + [q for q, _ in QUESTIONS] for w in re.findall("[a-z]+", t.lower())} | {"increase", "decrease", "strong", "weak", "increases", "decreases", "price", "queen", "king", "crane"}
keep = sorted(set(range(10000)) | {I[w] for w in need if w in I} | {I[w] for v in R["near"].values() for w, _ in v}); np.savez_compressed(os.path.join(HERE, "../data/words_small.npz"), words=np.array([W[i] for i in keep]), vectors=M[keep].astype("f2")); print(R["near"], R["cos"], R["king"], R["price"], len(keep))
