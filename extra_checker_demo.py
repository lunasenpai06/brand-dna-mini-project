"""Leave-one-out demo of the distinctiveness checker: score every brand as if it were a NEW entrant to its own industry
(python extra_checker_demo.py -> outputs/checker_leave_one_out.csv + printed summary; numbers quoted in the report)."""
import numpy as np, pandas as pd
import visual_analysis as va, distinctiveness as dn

meta, feats = va.load(); rows = []
for i in range(len(meta)):
    L = dict(blocks={sp: feats[sp][i] for sp in va.spaces()}, hex=meta.hex[i])
    r = dn.score(L, meta.industry[i], exclude_idx=i)
    c = r["spaces"]["combined"]
    if r.get("empty"): continue
    rows.append(dict(brand=meta.brand[i], industry=meta.industry[i], closest=meta.brand[c["closest"]], sim=c["max_sim"], distinct_pct=c["distinct_pct"],
                     colour_pct=r["spaces"]["colour"]["distinct_pct"], shape_pct=r["spaces"]["shape"]["distinct_pct"], design_pct=r["spaces"]["design"]["distinct_pct"]))
d = pd.DataFrame(rows); d.to_csv("outputs/checker_leave_one_out.csv", index=False)
for ind in ["Automotive", "Technology"]:
    g = d[d.industry == ind].sort_values("distinct_pct", ascending=False)
    print(f"\n{ind} (n={len(g)})  most distinct:", ", ".join(f"{b} {p:.0f}%" for b, p in zip(g.brand[:3], g.distinct_pct[:3])))
    print(f"{' ' * len(ind)}            most crowded :", ", ".join(f"{b} {p:.0f}% (~{c} {s:.2f})" for b, p, c, s in zip(g.brand[-3:], g.distinct_pct[-3:], g.closest[-3:], g.sim[-3:])))
big = d[d.industry.isin(meta.industry.value_counts()[lambda s: s >= 10].index)]
print("\nMedian 'more distinct than' by feature (industries with >=10 brands):", big[["distinct_pct", "colour_pct", "shape_pct", "design_pct"]].median().round(0).to_dict())
