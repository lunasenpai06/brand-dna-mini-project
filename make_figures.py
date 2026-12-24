"""Generate the report / README figures into outputs/  (python make_figures.py)."""
import os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from PIL import Image
import visual_analysis as va, grid_generator as gg, explorer as ex

from visual_analysis import FAMILIES, colour_family


def fig_arrangements():
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.4))
    for ax, k in zip(axs, ["raster", "random", "similarity"]):
        o, c, r = gg.arrange(k); ax.imshow(gg.render_grid(o, c, r, 48)); ax.axis("off")
        ax.set_title(f"{gg.ARRANGEMENTS[k]}\nneighbour-similarity = {gg.grid_quality(o, c, r):.2f}", fontsize=10, pad=8)
    fig.tight_layout(rect=[0, 0, 1, 0.97]); fig.savefig("outputs/fig_arrangements.png", dpi=170); plt.close(fig)


def fig_spaces(brand="Ferrari", k=6):
    m = va.load()[0]; i = ex.idx_of(brand); sps = ["colour", "shape", "design", "combined"]
    fig, axs = plt.subplots(len(sps), k + 1, figsize=(1.5 * (k + 1), 1.65 * len(sps)))
    for r, sp in enumerate(sps):
        nb, sc = va.neighbours(i, k, sp)
        for c, j in enumerate([i, *nb]):
            axs[r, c].imshow(Image.open(m.image[j])); axs[r, c].axis("off")
            axs[r, c].set_title(m.brand[j] if c else f"{brand}\n[{sp}]", fontsize=7, color="#c00" if c == 0 else "black")
    fig.tight_layout(); fig.savefig("outputs/fig_feature_spaces.png", dpi=170); plt.close(fig)


def fig_maps():
    m = va.load()[0]; fig, axs = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, sp in zip(axs, ["colour", "shape", "combined"]):
        P = va.project2d(sp, "tsne", 0)
        for ind, g in m.groupby("industry"):
            ax.scatter(P[g.index, 0], P[g.index, 1], s=26, c=ex.INDUSTRY_COLOURS.get(ind, "#888"), label=ind, alpha=.85, lw=0)
        ax.set_title(f"t-SNE of {sp} features", fontsize=10); ax.set_xticks([]); ax.set_yticks([])
    axs[0].legend(fontsize=7, frameon=False); fig.tight_layout(); fig.savefig("outputs/fig_maps.png", dpi=170); plt.close(fig)


def fig_cross_pairs(n=6):
    m = va.load()[0]; pairs = va.cross_pairs("combined", m.industry.values, n)
    fig, axs = plt.subplots(2, n, figsize=(1.9 * n, 4.1))
    for c, (a, ia, b, ib, s) in enumerate(pairs):
        for r, (nm, ind) in enumerate([(a, ia), (b, ib)]):
            axs[r, c].imshow(Image.open(m.image[ex.idx_of(nm)])); axs[r, c].axis("off"); axs[r, c].set_title(f"{nm}\n{ind}", fontsize=7)
        axs[0, c].text(0.5, 1.32, f"cos {s:.2f}", transform=axs[0, c].transAxes, ha="center", fontsize=8, weight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93]); fig.savefig("outputs/fig_cross_industry_pairs.png", dpi=170); plt.close(fig)


def fig_colour_by_tier():
    m = va.load()[0].copy(); m["family"] = m.hex.map(colour_family)
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
    for ax, by, order in zip(axs, ["tier", "industry"], [["luxury", "premium", "mass"], list(m.industry.value_counts().index[:10])]):
        t = pd.crosstab(m[by], m.family, normalize="index").reindex(order)[FAMILIES]
        t.plot.barh(stacked=True, ax=ax, color=["#222", "#e5483b", "#8bc34a", "#3b82f6"], width=.75, legend=False)
        ax.set_xlabel("share of brands"); ax.set_ylabel(""); ax.set_title(f"Colour family by {by}", fontsize=10)
    h, _ = axs[0].get_legend_handles_labels()
    from matplotlib.patches import Patch
    fig.legend([Patch(color=c) for c in ["#222", "#e5483b", "#8bc34a", "#3b82f6"]], FAMILIES, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig("outputs/fig_colour_family.png", dpi=170); plt.close(fig)
    print(pd.crosstab(m.tier, m.family, normalize="index").round(2).to_string()); print(pd.crosstab(m.tier, m.family).to_string())


def main():
    os.makedirs("outputs", exist_ok=True)
    for f in [fig_arrangements, fig_spaces, fig_maps, fig_cross_pairs, fig_colour_by_tier]:
        f()
    print("figures saved in outputs/")


if __name__ == "__main__":
    main()
