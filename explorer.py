"""
Shared UI logic for BOTH apps (app_gradio.py and app_streamlit.py): filters -> grid image, neighbours,
details table, palette comparison and map. The apps only add widgets around these functions.
"""
import os
from functools import lru_cache
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import visual_analysis as va
import grid_generator as gg

CELL = 44
DEFAULT_BRAND = os.environ.get("BRAND_DNA_DEFAULT_BRAND")      # optional: pre-select a brand (handy for demos / screenshots)
INDUSTRY_COLOURS = {"Software & Dev Tools": "#2563eb", "Internet & Social": "#06b6d4", "Hardware & Electronics": "#64748b", "AI & Data": "#8b5cf6",
                    "Fintech & Crypto": "#f59e0b", "Gaming": "#ec4899", "Mobility & Transport": "#10b981", "Operating Systems": "#84cc16",
                    "Automotive": "#ef4444", "Technology": "#0ea5e9", "Fashion": "#a855f7", "Lifestyle": "#14b8a6", "Food & Beverage": "#f97316", "Luxury": "#111827"}


def meta():
    return va.load()[0]


def brand_names():
    return sorted(meta().brand.tolist(), key=str.lower)


def industries():
    return sorted(meta().industry.unique())


def tiers():
    return ["luxury", "premium", "mass", "unrated"]


@lru_cache(maxsize=32)
def layout(arrangement, space):
    return gg.arrange(arrangement, space)


def idx_of(name):
    m = meta()
    hit = np.where(m.brand == name)[0]
    return int(hit[0]) if len(hit) else None


def visible_mask(inds, trs, search):
    m = meta(); v = m.industry.isin(inds).values & m.tier.isin(trs).values
    if search and search.strip():
        v &= m.brand.str.lower().str.contains(search.strip().lower(), regex=False).values
    return v


def item_at(x, y, arrangement, space):
    order, cols, rows = layout(arrangement, space)
    return gg.cell_to_item(x, y, order, cols, CELL)


def explore(arrangement="similarity", space="combined", inds=None, trs=None, search="", k=8, brand=None, other_industry=False):
    m = meta(); inds = inds or industries(); trs = trs or tiers()
    order, cols, rows = layout(arrangement, space)
    vis = visible_mask(inds, trs, search)
    sel = idx_of(brand) if brand else None
    nb, sc = (va.neighbours(sel, k, space, other_industry) if sel is not None else (np.array([], int), np.array([])))
    out = dict(grid=gg.render_grid(order, cols, rows, CELL, sel, nb, vis), sel=sel, nb=nb, sc=sc,
               quality=gg.grid_quality(order, cols, rows, space), n_visible=int(vis.sum()))
    out["detail"] = detail_md(sel, nb, sc, space)
    out["compare"] = compare_md(sel, k=5)
    out["palette"] = palette_fig(sel, nb)
    out["map"] = map_fig(space, sel, nb)
    out["gallery"] = [(Image.open(m.image[i]), f"{m.brand[i]} · {s:.2f}") for i, s in zip(nb, sc)]
    return out


def detail_md(sel, nb, sc, space):
    m = meta()
    if sel is None:
        return "**Click a logo in the grid** (Gradio) or pick a brand to inspect it and highlight its look-alikes."
    r = m.iloc[sel]
    s = (f"### {r.brand}\n**Industry:** {r.industry} · **Tier:** {r.tier} · **Brand colour:** `{r.hex}` · "
         f"**Aspect (w/h):** {r.aspect:.2f}  \n*Source: {r.source}*\n\n"
         f"**Most similar in _{va.SPACE_LABELS[space]}_ (cosine):**\n\n| # | Brand | Industry | Cosine |\n|---|---|---|---|\n")
    for rank, (j, c) in enumerate(zip(nb, sc), 1):
        s += f"| {rank} | {m.brand[j]} | {m.industry[j]} | {c:.3f} |\n"
    return s


def compare_md(sel, k=5):
    """Top-k neighbours of the selected brand in every feature space, side by side."""
    if sel is None: return ""
    m = meta(); cols = {sp: va.neighbours(sel, k, sp)[0] for sp in va.spaces()}
    s = "**Same brand, different feature spaces** (top %d)\n\n| # | " % k + " | ".join(cols) + " |\n|---|" + "---|" * len(cols) + "\n"
    for r in range(k):
        s += f"| {r + 1} | " + " | ".join(f"{m.brand[cols[sp][r]]} · {m.industry[cols[sp][r]]}" for sp in cols) + " |\n"
    return s


def palette_fig(sel, nb):
    if sel is None: return None
    m = meta(); ids = [sel] + list(nb)
    fig, ax = plt.subplots(figsize=(max(8, 0.95 * len(ids)), 1.8))
    for x, i in enumerate(ids):
        ax.add_patch(plt.Rectangle((x, 0.35), 0.9, 0.65, color=m.hex[i], ec="#111" if x == 0 else "#ccc", lw=2.5 if x == 0 else 0.8))
        ax.text(x + .45, .22, m.brand[i], ha="center", va="top", fontsize=7, rotation=0)
        ax.text(x + .45, .05, m.hex[i], ha="center", va="top", fontsize=6, color="#555")
    ax.set_xlim(0, len(ids)); ax.set_ylim(-0.25, 1.05); ax.axis("off"); ax.set_title("Brand colours: selected (black border) vs look-alikes", fontsize=9)
    fig.tight_layout(); return fig


def map_fig(space, sel, nb):
    m = meta(); P = va.project2d(space, "tsne", 0)
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    for ind, g in m.groupby("industry"):
        ax.scatter(P[g.index, 0], P[g.index, 1], s=22, c=INDUSTRY_COLOURS.get(ind, "#888"), label=ind, alpha=.8, lw=0)
    if sel is not None:
        ax.scatter(P[nb, 0], P[nb, 1], s=90, facecolors="none", edgecolors="#ff7800", lw=1.8)
        ax.scatter(P[sel, 0], P[sel, 1], s=130, facecolors="none", edgecolors="black", lw=2.2)
        for j in [sel, *nb[:5]]: ax.annotate(m.brand[j], P[j], fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.legend(fontsize=7, frameon=False, loc="best"); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"t-SNE map · {va.SPACE_LABELS[space].split(' (')[0]}", fontsize=9); fig.tight_layout(); return fig


def checker_fig(res):
    """Bar chart: similarity of the closest existing brand in each feature space (taller = more crowded)."""
    m = meta(); sps = list(res["spaces"]); vals = [res["spaces"][s]["max_sim"] for s in sps]
    fig, ax = plt.subplots(figsize=(6, 2.8)); bars = ax.bar(sps, vals, color=["#3b82f6" if s != "combined" else "#111827" for s in sps])
    for b, s in zip(bars, sps):
        r = res["spaces"][s]; ax.text(b.get_x() + b.get_width() / 2, b.get_height() + .02, f"{m.brand[r['closest']]}\n{r['max_sim']:.2f}", ha="center", fontsize=7)
    ax.set_ylim(0, 1.25); ax.set_ylabel("similarity of closest brand"); ax.set_title(f"How close is the nearest {res['industry']} brand, per cue?", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False); fig.tight_layout(); return fig


def _fig_to_image(f):
    import io
    b = io.BytesIO(); f.savefig(b, format="png", dpi=110); plt.close(f); b.seek(0); return Image.open(b).convert("RGB")


def checker_outputs(path, industry):
    """-> (markdown, processed-logo image, gallery of closest brands, PIL chart image) for the logo checker tabs.
    The markdown has the three strategy sections (Brand DNA / Competitive intelligence / Strategic insights);
    the chart image has two panels: closest-brand similarity per cue, and the logo's DNA percentiles."""
    import distinctiveness as dn, brand_strategy as bs
    L, res = dn.check(path, industry, k=6); m = meta(); top = res["spaces"]["combined"]["top"]
    gal = [(Image.open(m.image[i]), f"{m.brand[i]} · {s:.2f}") for i, s in top]
    if res.get("empty") or res["n"] < 2:
        return dn.report_md(res), L["image"], gal, None
    ims = [_fig_to_image(checker_fig(res)), _fig_to_image(bs.dna_fig(L, res))]
    canvas = Image.new("RGB", (sum(i.width for i in ims), max(i.height for i in ims)), "white"); xx = 0
    for i in ims: canvas.paste(i, (xx, 0)); xx += i.width
    return bs.report_md(L, res), L["image"], gal, canvas
