import json, sys, itertools
from collections import defaultdict
def pk(i, j): return f"sub{min(i,j)}{max(i,j)}"
def forests():
    out = []
    for p in itertools.product(*[[None] + [j for j in range(3) if j != i] for i in range(3)]):
        ok = True
        for i in range(3):
            seen = set(); c = i
            while c is not None and c not in seen:
                seen.add(c); c = p[c]
            if c is not None: ok = False
        if ok: out.append(p)
    return out
F = forests()
def cost(o, p, k): return sum(o[f"raw{i}"][k] if p[i] is None else o[pk(i, p[i])][k] for i in range(3))
def depth(p): return max(sum(1 for _ in iter(lambda c=[i]: (c.__setitem__(0, p[c[0]]), c[0])[1], None)) for i in range(3))
rows = []
for f in sys.argv[1:]: rows += json.load(open(f))
def label(r):
    if r["cat"] == "ids": return "ids"
    if r["layer"] == "VRayBumpNormals": return "normals"
    if r["layer"] == "VRayAO": return "grey"
    return r["cat"]
STAR = [p for p in F if all(q is None or p[q] is None for q in p)]
agg = defaultdict(lambda: defaultdict(int)); hist = defaultdict(int)
for r in rows:
    o = r["o"]; d = {}
    d["none"] = cost(o, (None,)*3, 0)
    d["subG"] = cost(o, (1, None, 1), 0)
    d["star_oracle"] = min(cost(o, p, 0) for p in STAR)
    d["forest_oracle"] = min(cost(o, p, 0) for p in F)
    for k, nm in ((1, "est"), (2, "cheap")):
        d["star_" + nm] = cost(o, min(STAR, key=lambda p: cost(o, p, k)), 0)
        bp = min(F, key=lambda p: cost(o, p, k)); d["forest_" + nm] = cost(o, bp, 0)
        # margin: only leave 'none' if estimated gain > 3%
        e0 = cost(o, (None,)*3, k)
        d["forest_" + nm + "_m3"] = cost(o, bp if cost(o, bp, k) < 0.97 * e0 else (None,)*3, 0)
        if k == 2: hist[(label(r), bp)] += 1
    # static by-name policy: forest_cheap except ids / normals never
    d["policy"] = d["none"] if label(r) in ("ids", "normals") else d["forest_cheap"]
    for key in ((r["view"], label(r)), (r["view"], "ALL")):
        for k, v in d.items(): agg[key][k] += v
keys = ["subG", "star_oracle", "star_est", "star_cheap", "forest_oracle", "forest_est", "forest_cheap", "forest_est_m3", "forest_cheap_m3", "policy"]
for key, d in sorted(agg.items()):
    print(f"{key[0]:4s} {key[1]:8s} none={d['none']:>10,}  " + "  ".join(f"{k}={(d['none']/d[k]-1)*100 if d[k] else 0:+.1f}" for k in keys))
print(len(F), "forests", len(STAR), "stars")
for k, v in sorted(hist.items(), key=lambda kv: (kv[0][0], -kv[1])): print(k, v)
