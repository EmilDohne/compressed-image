import json, itertools, sys
from collections import defaultdict
sys.argv = ["x"]; exec(open("forest.py").read().split("rows = []")[0])
STAR = [p for p in F if all(q is None or p[q] is None for q in p)]
meta = json.load(open("../cache/meta.json"))
tot = defaultdict(int); trip = defaultdict(int)
for m in meta: tot[(m["view"], m["image"][:5])] += m["real"]
res = defaultdict(lambda: defaultdict(int))
import glob
for f in glob.glob("colour_*.json"):
    for r in json.load(open(f)):
        o = r["o"]; k = (r["view"], r["image"][:5])
        e0 = cost(o, (None,)*3, 2); bp = min(F, key=lambda p: cost(o, p, 2))
        if cost(o, bp, 2) >= 0.99 * e0: bp = (None,)*3
        res[k]["none"] += cost(o, (None,)*3, 0); res[k]["sel"] += cost(o, bp, 0)
        res[k]["oracle"] += min(cost(o, p, 0) for p in F); res[k]["subG"] += cost(o, (1, None, 1), 0)
        bs = min(STAR, key=lambda p: cost(o, p, 2))
        if cost(o, bs, 2) >= 0.99 * e0: bs = (None,)*3
        res[k]["star"] += cost(o, bs, 0)
for k in sorted(res):
    d = res[k]; T = tot[k]
    print(f"{k[0]:4s} {k[1]} file_real={T:>10,} triples_proxy={d['none']:>10,} | whole-file gain: subG={T/(T-d['none']+d['subG'])*100-100:+.1f}% star_sel={T/(T-d['none']+d['star'])*100-100:+.1f}% forest_sel={T/(T-d['none']+d['sel'])*100-100:+.1f}% oracle={T/(T-d['none']+d['oracle'])*100-100:+.1f}%")
