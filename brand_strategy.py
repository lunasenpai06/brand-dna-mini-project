"""
Brand strategy report = the three questions a marketer asks about a logo:
  1. Brand DNA               - what makes this logo visually recognisable?  (its signature traits vs. the industry)
  2. Competitive intelligence - who does it look like, and on which cue?     (closest competitors, crowded cues, colour share)
  3. Strategic insights       - how can it differentiate?                    (rule-based recommendations from 1 and 2)

Everything is computed from the dataset (no extra model). The recommendations are transparent rules over the numbers
above - descriptive, not causal, and visual-only. Used by the apps ("Logo checker" tab) and `run_native.py check`.
"""
import os
import numpy as np
import visual_analysis as va
import extract_features as ef

# (index in design_desc, short name, phrase for the LOW end, phrase for the HIGH end)
TRAITS = [(0, "ink fill", "light, airy mark", "heavy, solid mark"),
          (2, "left-right symmetry", "asymmetric", "highly symmetric"),
          (4, "detail (edge density)", "very simple", "intricate"),
          (5, "separate parts", "a single connected mark", "many separate parts"),
          (1, "width vs. height", "tall / compact", "wide, wordmark-like"),
          (8, "colour saturation", "muted or monochrome", "vivid"),
          (9, "brightness", "dark", "light")]


def raw_design():
    """Raw (unscaled) design descriptors of every brand; cached in features/design_raw.npy."""
    p = "features/design_raw.npy"
    if os.path.exists(p): return np.load(p)
    from PIL import Image
    m = va.load()[0]
    d = np.array([ef.design_desc(np.asarray(Image.open(f).convert("RGB")), a, h) for f, a, h in zip(m.image, m.aspect, m.hex)])
    np.save(p, d.astype(np.float32)); return d


def analyse(L, res):
    """-> dict with the three sections' data, for logo L scored as `res` (from distinctiveness.score)."""
    meta = va.load()[0]; idx = np.asarray(res["idx"]); R = raw_design()[idx]; x = L["raw_design"]
    traits = []
    for j, name, lo, hi in TRAITS:
        pct = float(((R[:, j] < x[j]).sum() + 0.5 * (R[:, j] == x[j]).sum()) / len(R) * 100)   # mid-rank percentile (ties count half)
        sd = R[:, j].std() + 1e-9
        traits.append(dict(name=name, pct=pct, z=float((x[j] - R[:, j].mean()) / sd), phrase=hi if pct >= 50 else lo,
                           extreme=max(pct, 100 - pct), j=j, lo=lo, hi=hi))
    fams = [va.colour_family(h) for h in meta.hex[idx]]
    share = {f: float(np.mean([a == f for a in fams])) for f in va.FAMILIES}
    out = dict(traits=traits, family_share=share, n=len(idx))
    c = res["spaces"]["combined"]
    if c["closest"] is not None:                      # what the draft has in common with its nearest competitor
        i = c["closest"]; Rall = raw_design(); shared = []
        for t in traits:
            sdv = R[:, t["j"]].std() + 1e-9
            if abs(Rall[i, t["j"]] - x[t["j"]]) / sdv < 0.35:
                shared.append(t["phrase"] if t["extreme"] >= 60 else f"typical {t['name']}")
        out["shared_with_closest"] = shared
    return out


def _cue_order(res):
    d = {s: r["distinct_pct"] for s, r in res["spaces"].items() if s in ("colour", "shape", "design") and r["distinct_pct"] == r["distinct_pct"]}
    return sorted(d, key=d.get)


def report_md(L, res):
    """Markdown with the three sections."""
    import distinctiveness as dn
    meta = va.load()[0]
    if res.get("empty") or res["n"] < 2:
        return dn.report_md(res)
    a = analyse(L, res); c = res["spaces"]["combined"]; ind = res["industry"]; fam = res["colour_family"]
    s = f"#### Verdict: {res['verdict']}" + (f" (more distinct than {c['distinct_pct']:.0f}% of {ind} brands)\n" if c["distinct_pct"] == c["distinct_pct"] else "\n")
    # ---- 1 DNA
    sig = sorted(a["traits"], key=lambda t: -t["extreme"]); strong = [t for t in sig if t["extreme"] >= 80][:3]
    s += f"\n### 1 · Brand DNA — what makes it recognisable?\n"
    s += f"Colour `{res['hex']}` ({fam}"
    s += f"; used by {a['family_share'][fam]:.0%} of {ind} brands). " if True else ""
    if strong:
        s += "**Signature traits** (vs. the {} brands in {}): ".format(a["n"], ind) + "; ".join(
            f"**{t['phrase']}** ({t['name']}: higher than {min(t['pct'], 99):.0f}% of them)" if t["pct"] >= 50 else f"**{t['phrase']}** ({t['name']}: lower than {min(100 - t['pct'], 99):.0f}% of them)" for t in strong) + ".\n"
    else:
        s += "No trait is extreme: the logo sits close to the industry's typical look on every descriptor, so it has **no strong visual signature** yet.\n"
    # ---- 2 competitive intelligence
    s += "\n### 2 · Competitive intelligence — how does it compare?\n"
    top = ", ".join(f"{meta.brand[i]} ({sc:.2f})" for i, sc in c["top"][:5])
    s += f"Closest competitors (combined similarity): {top}.\n\n"
    body = dn.report_md(res); body = body[body.index("| Feature"):]     # table + colour note + caveat from the checker
    s += body + "\n"
    s += "\n**Colour families in this industry:** " + ", ".join(f"{f} {v:.0%}" for f, v in a["family_share"].items()) + ".\n"
    # ---- 3 strategy
    s += "\n### 3 · Strategic insights — how can it differentiate?\n"
    rec = []
    share = a["family_share"][fam]; free = min(a["family_share"], key=a["family_share"].get)
    if share >= 0.40: rec.append(f"**Colour is crowded:** {share:.0%} of {ind} brands use the {fam} family. The least-used family is *{free}* ({a['family_share'][free]:.0%}); moving there would separate the brand at a glance.")
    elif share <= 0.15: rec.append(f"**Colour is a differentiator:** only {share:.0%} of {ind} brands use {fam}. Protect it and use it consistently.")
    else: rec.append(f"**Colour is neutral:** {share:.0%} of {ind} brands share the {fam} family, so colour neither helps nor hurts much.")
    order = _cue_order(res)
    if order and res["spaces"][order[0]]["distinct_pct"] < 40:
        w = order[0]; r = res["spaces"][w]
        rec.append(f"**The most crowded cue is {w}** (closest: {meta.brand[r['closest']]}, {r['max_sim']:.2f}; more distinct than only {r['distinct_pct']:.0f}% of the industry). Redesign this cue first.")
    if a.get("shared_with_closest"):
        rec.append(f"**Against {meta.brand[c['closest']]}** (nearest look-alike, {c['max_sim']:.2f}) the draft shares: {', '.join(a['shared_with_closest'])}. Changing any one of these is the quickest way to move away from it.")
    typical = [t for t in a["traits"] if t["extreme"] < 65]
    if typical and c["distinct_pct"] == c["distinct_pct"] and c["distinct_pct"] < 75:
        t = min(typical, key=lambda t: t["extreme"])
        rec.append(f"**Room to stand out on {t['name']}:** the draft is mid-range here, as most competitors are. Pushing it to an extreme ({t['lo']} or {t['hi']}) would add a signature trait.")
    if strong:
        t = strong[0]; rec.append(f"**Keep:** the logo's strongest trait is *{t['phrase']}*. It is what makes it recognisable, so keep it through redesigns.")
    s += "\n".join(f"- {r}" for r in rec)
    s += "\n\n*Recommendations are rule-based readings of the numbers above (visual similarity within this dataset only), not causal claims or legal advice.*"
    return s


def dna_fig(L, res):
    """Percentile bars: where the draft sits among the industry's brands on each design trait (50 = typical)."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    a = analyse(L, res); t = a["traits"][::-1]
    fig, ax = plt.subplots(figsize=(6, 2.8)); ax.barh([x["name"] for x in t], [x["pct"] for x in t], color=["#ef4444" if x["extreme"] >= 80 else "#94a3b8" for x in t])
    ax.axvline(50, color="#111827", lw=1, ls="--"); ax.set_xlim(0, 100); ax.set_xlabel(f"percentile among {a['n']} {res['industry']} brands (50 = typical)")
    ax.set_title("Brand DNA: where the logo sits on each trait (red = signature)", fontsize=9); ax.tick_params(labelsize=7)
    ax.spines[["top", "right"]].set_visible(False); fig.tight_layout(); return fig
