# ===================================================================
# ch20_seeds.py -- Chapter 20: the Q-learning of the Python corner with 30 seeds.  How often is the whole
# policy right after 100,000 years?  Writes the key "seeds" of ch20_results.json.
# ===================================================================
import collections, contextlib, io, json, os, re
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "ch20_results.json"); P = {}
c = open(os.path.join(HERE, "ch20_bridge.py"), encoding="utf8").read(); assert "default_rng(1)" in c
for seed in range(1, 31):
    b = io.StringIO()
    with contextlib.redirect_stdout(b): exec(c.replace("default_rng(1)", "default_rng(%d)" % seed), {})
    P[str(seed)] = [int(v) for v in b.getvalue().split("[")[-1].strip(" ]\n").split(",")]
print(collections.Counter(map(tuple, P.values()))); r = json.load(open(OUT)); r["seeds"] = P; json.dump(r, open(OUT, "w"), indent=1)
