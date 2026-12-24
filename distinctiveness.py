"""
Logo DISTINCTIVENESS CHECKER - "will my new logo stand out in the industry I'm entering?"

A draft logo (PNG / JPG / WEBP / SVG) is processed exactly like the dataset logos (white canvas, same features, same
design-descriptor scaling) and compared with the existing brands of the chosen industry (or all brands).

Score = "more distinct than X% of existing brands":
  * s_new    = cosine similarity between the draft and its closest existing brand in the industry
  * baseline = for every existing brand in the industry, the similarity to ITS closest in-industry neighbour
  * X        = share of existing brands whose nearest-neighbour similarity is >= s_new
  (high X -> the draft is further from the pack than most brands are from each other; low X -> crowded territory)
Computed per feature space (colour / shape / design / combined [/ clip]) so you can see WHICH cue is crowded.
Visual similarity only - NOT legal trademark advice.   CLI:  python run_native.py check my_logo.png --industry Fashion
"""
import json
import numpy as np
from PIL import Image
import visual_analysis as va
import prepare_dataset as prep
import extract_features as ef

VERDICTS = [(75, "Stands out"), (40, "Typical for this industry"), (0, "Crowded territory")]
NEAR_DUP = 0.85


def logo_blocks(source, hexcol=None):
    """source: file path (png/jpg/svg...) or PIL image. Returns the feature blocks of the new logo."""
    if isinstance(source, str):
        im = prep.load_logo(source, hexcol)
    else:
        rgba = source.convert("RGBA"); im = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("RGB")
    std, aspect = prep.standardise(im)
    hexcol = (hexcol or prep.dominant_hex(std)).upper(); rgb = np.asarray(std)
    info = json.load(open("features/info.json")); st = np.load("features/design_stats.npz")
    raw = ef.design_desc(rgb, aspect, hexcol)                    # raw descriptors, also used by brand_strategy.py
    b = {"colour": ef.l2(ef.colour_hist(rgb)), "shape": ef.l2(ef.hog_feat(rgb)),
         "design": ef.l2((raw - st["mean"]) / (st["std"] + 1e-9))}
    if "clip" in info["blocks"]:
        import tempfile, os
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "x.png"); std.save(p); b["clip"] = ef.l2(ef.clip_feats([p]))[0]
    b["combined"] = ef.l2(np.hstack([info["weights"][k] * b[k] for k in info["blocks"]]))
    return dict(blocks=b, image=std, hex=hexcol, aspect=aspect, raw_design=raw)


def score(L, industry="All industries", k=5, exclude_idx=None):
    """Compare prepared logo L (from logo_blocks) with the existing brands of `industry`."""
    meta, feats = va.load()
    idx = np.arange(len(meta)) if industry in (None, "All industries") else np.where(meta.industry == industry)[0]
    if exclude_idx is not None: idx = idx[idx != exclude_idx]
    res = dict(industry=industry or "All industries", n=len(idx), spaces={}, hex=L["hex"], reliable=len(idx) >= 10, idx=idx)
    if len(idx) == 0:                              # e.g. leave-one-out in a one-brand industry: nothing to compare with
        res["verdict"] = "Not enough brands to judge"; res["near_duplicate"] = False; res["empty"] = True
        res["spaces"] = {sp: dict(max_sim=float("nan"), closest=None, distinct_pct=float("nan"), top=[]) for sp in va.spaces()}
        res.update(colour_family=va.colour_family(L["hex"]), colour_family_share=0.0, colour_family_n=0)
        return res
    for sp in va.spaces():
        X = feats[sp][idx].astype(float); X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
        s = X @ L["blocks"][sp]; S = X @ X.T; np.fill_diagonal(S, -9)
        base = S.max(1) if len(idx) > 1 else np.array([])
        top = np.argsort(-s)[:k]
        res["spaces"][sp] = dict(max_sim=float(s.max()), closest=int(idx[s.argmax()]),
                                 distinct_pct=float((base >= s.max()).mean() * 100) if len(base) else float("nan"),
                                 top=[(int(idx[j]), float(s[j])) for j in top])
    c = res["spaces"]["combined"]; res["verdict"] = next(v for t, v in VERDICTS if not c["distinct_pct"] < t) if c["distinct_pct"] == c["distinct_pct"] else "Not enough brands to judge"
    res["near_duplicate"] = c["max_sim"] >= NEAR_DUP
    fam = va.colour_family(L["hex"]); same = [va.colour_family(h) == fam for h in meta.hex[idx]]
    res["colour_family"] = fam; res["colour_family_share"] = float(np.mean(same)) if len(idx) else 0.0; res["colour_family_n"] = int(np.sum(same))
    return res


def check(source, industry="All industries", hexcol=None, k=5):
    L = logo_blocks(source, hexcol); res = score(L, industry, k)
    c = res["spaces"]["combined"]
    if c["max_sim"] > 0.98:                       # the logo IS already in the dataset -> score it against the OTHER brands
        dup = c["closest"]; res = score(L, industry, k, exclude_idx=dup); res["already_in_dataset"] = va.load()[0].brand[dup]
    return L, res


def report_md(res):
    meta = va.load()[0]; c = res["spaces"]["combined"]
    s = f"ℹ️ This logo is already in the dataset (**{res['already_in_dataset']}**), so it was scored against the *other* brands.\n\n" if res.get("already_in_dataset") else ""
    s += (f"### Verdict: **{res['verdict']}**\n"
         f"Compared with **{res['n']} existing brands** ({res['industry']}). The draft is more distinct than **{c['distinct_pct']:.0f}%** of them "
         f"(by combined features).\n\n" if c["distinct_pct"] == c["distinct_pct"] else "### Not enough brands in this industry to judge.\n\n")
    if res["near_duplicate"]:
        s += f"⚠️ **Very close to {meta.brand[c['closest']]}** (cosine {c['max_sim']:.2f}). Visually near-identical marks are a risk. *This is a visual measure, not legal advice.*\n\n"
    if not res["reliable"]:
        s += f"*Only {res['n']} brands in this group - treat the score as a rough guide.*\n\n"
    s += "| Feature | Closest brand | Similarity | Distinct vs. industry |\n|---|---|---|---|\n"
    for sp, r in res["spaces"].items():
        d = f"{r['distinct_pct']:.0f}%" if r["distinct_pct"] == r["distinct_pct"] else "n/a"
        s += f"| {sp} | {meta.brand[r['closest']]} ({meta.industry[r['closest']]}) | {r['max_sim']:.2f} | {d} |\n"
    s += (f"\n**Colour:** the draft's colour `{res['hex']}` is in the *{res['colour_family']}* family, which "
          f"{res['colour_family_n']} of {res['n']} brands here ({res['colour_family_share']:.0%}) also use.\n\n"
          "*Read the table: a low 'distinct' value on one row shows which cue (colour, shape, design) is crowded. "
          "Visual similarity only - checked against this dataset's brands, not the whole market.*")
    return s
