import json, sys
from collections import defaultdict
P = [(0, 1), (0, 2), (1, 2)]
def pk(pre, i, j): return f"{pre}{min(i,j)}{max(i,j)}"
def configs(o, k=0):
    """k: 0 bytes, 1 est, 2 cheap. Returns {config: (value per channel list)}"""
    v = lambda n: o[n][k]
    c = {"none": [v("raw0"), v("raw1"), v("raw2")]}
    for pre in ("sub", "xor", "rsub"):
        for r in range(3):
            c[f"{pre}_ref{r}"] = [v(f"raw{i}") if i == r else v(pk(pre, i, r)) for i in range(3)]
    c["chain012"] = [v("raw0"), v("sub01"), v("sub12")]
    for g in range(3):
        a, b = [x for x in range(3) if x != g]
        c[f"ycocg{g}"] = [v(pk("sub", a, b)), v(f"ycocg_cg{g}"), v(f"ycocg_y{g}")]
        c[f"rct{g}"] = [v(f"rct_y{g}"), v(pk("sub", a, g)), v(pk("sub", b, g))]
        c[f"avg{g}"] = [v(f"raw{a}"), v(f"raw{b}"), v(f"avg{g}")]
    return c
def star_choice(o, k, pre="sub"):
    """best star: per ref, each other channel min(raw, sub). returns list of (ref, mask) -> value by metric k"""
    out = {}
    for r in range(3):
        for mask in range(4):
            others = [i for i in range(3) if i != r]
            tot = o[f"raw{r}"][k]
            for bit, i in enumerate(others):
                tot += o[pk(pre, i, r)][k] if mask >> bit & 1 else o[f"raw{i}"][k]
            out[(r, mask)] = tot
    return out
rows = []
for f in sys.argv[1:]:
    rows += json.load(open(f))
def label(r):
    if r["cat"] == "ids": return "ids"
    if r["layer"] in ("VRayBumpNormals",): return "normals"
    return r["cat"]
agg = defaultdict(lambda: defaultdict(int)); lay = defaultdict(lambda: defaultdict(int))
for r in rows:
    o = r["o"]; c = configs(o)
    d = {k: sum(x) for k, x in c.items()}
    sc = star_choice(o, 0); d["star_oracle"] = min(sc.values())
    d["sub_bestref"] = min(d[f"sub_ref{i}"] for i in range(3))
    d["xor_star_oracle"] = min(star_choice(o, 0, "xor").values())
    d["rsub_star_oracle"] = min(star_choice(o, 0, "rsub").values())
    d["ycocg_best"] = min(d[f"ycocg{i}"] for i in range(3)); d["rct_best"] = min(d[f"rct{i}"] for i in range(3))
    d["all_oracle"] = min(d.values())
    # fixed ref1 with per-channel choice
    d["ref1_choice"] = min(v for (rr, m), v in sc.items() if rr == 1)
    for k, nm in ((1, "sel_est"), (2, "sel_cheap")):
        e = star_choice(o, k); best = min(e, key=e.get); d[nm] = sc[best]
        e1 = {kk: vv for kk, vv in e.items() if kk[0] == 1}; best = min(e1, key=e1.get); d[nm + "_ref1"] = sc[best]
        # full family by estimator: none, sub_ref*, ycocg*, rct*
        ce = {kk: sum(x) for kk, x in configs(o, k).items() if kk.split("_")[0] in ("none", "sub") or kk[:3] in ("yco", "rct")}
        d[nm + "_family"] = d[min(ce, key=ce.get)]
    for key in ((r["view"], label(r)), (r["view"], "ALL")):
        for k, v in d.items(): agg[key][k] += v
    for k, v in d.items(): lay[(r["view"], r["image"][:5], r["layer"], r["trip"])][k] += v
keys = ["sub_ref0", "sub_ref1", "sub_ref2", "sub_bestref", "ref1_choice", "star_oracle", "chain012", "ycocg1", "ycocg_best", "rct1", "rct_best", "avg1",
        "xor_ref1", "xor_star_oracle", "rsub_ref1", "rsub_star_oracle", "all_oracle", "sel_est", "sel_cheap", "sel_est_ref1", "sel_cheap_ref1", "sel_est_family", "sel_cheap_family"]
def show(tab):
    for key, d in sorted(tab.items()):
        print(" ".join(map(str, key)), f"none={d['none']:,}")
        print("   " + "  ".join(f"{k}={(d['none']/d[k]-1)*100 if d[k] else float('inf'):+.1f}" for k in keys))
show(agg)
if "-l" in sys.argv or True:
    print("---- per layer: sub_ref1, star_oracle, ycocg1, all_oracle, sel_cheap")
    for key, d in sorted(lay.items()):
        if d["none"] == 0: continue
        print(f"{' '.join(map(str,key)):50s} none={d['none']:>9,} " + " ".join(f"{k}={(d['none']/d[k]-1)*100 if d[k] else 9999:+7.1f}" for k in ("sub_ref1", "ref1_choice", "star_oracle", "ycocg1", "rct1", "all_oracle", "sel_cheap", "sel_est")))
