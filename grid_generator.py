"""
Stage 5 - ARRANGE.  Place the brands on a grid in different orders and render the grid as an image.

Arrangements
  raster      original dataset order (row by row)
  random      seeded random permutation
  similarity  2-D t-SNE/PCA/UMAP map of the chosen feature space, then every item is assigned to its own grid
              cell by the optimal (Jonker-Volgenant) assignment that minimises total squared distance between
              each item's map position and its cell centre -> similar logos end up in neighbouring cells
  industry    grouped by industry (largest first), then ordered by hue inside each group
  hue         every logo ordered by the hue of its brand colour (greys last)
"""
import colorsys
from functools import lru_cache
import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import linear_sum_assignment
import visual_analysis as va

ARRANGEMENTS = {"raster": "Original order", "random": "Random order", "similarity": "Similarity order (t-SNE → grid)",
                "industry": "Grouped by industry", "hue": "Brand-colour hue"}


def grid_shape(n):
    cols = int(np.ceil(np.sqrt(n * 1.2))); rows = int(np.ceil(n / cols))
    return cols, rows


def _hue_key(hexcol):
    r, g, b = [int(hexcol[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    return (1, v, 0) if s < 0.15 else (0, h, v)        # saturated colours by hue, greys afterwards by value


def arrange(kind, space="combined", seed=0, proj="tsne"):
    """Return (order, cols, rows). order[c] = item index shown in cell c (row-major), -1 = empty cell."""
    meta = va.load()[0]; n = len(meta); cols, rows = grid_shape(n); cells = cols * rows
    order = np.full(cells, -1)
    if kind == "raster":
        order[:n] = np.arange(n)
    elif kind == "random":
        order[:n] = np.random.default_rng(seed).permutation(n)
    elif kind == "hue":
        order[:n] = sorted(range(n), key=lambda i: _hue_key(meta.hex[i]))
    elif kind == "industry":
        size = meta.industry.value_counts()
        order[:n] = sorted(range(n), key=lambda i: (-size[meta.industry[i]], meta.industry[i], _hue_key(meta.hex[i])))
    elif kind == "similarity":
        P = va.project2d(space, proj, seed)
        P = (P - P.min(0)) / (np.ptp(P, axis=0) + 1e-9)                         # map to the unit square
        cx, cy = np.meshgrid((np.arange(cols) + .5) / cols, (np.arange(rows) + .5) / rows)
        C = np.c_[cx.ravel(), cy.ravel()]
        cost = ((P[:, None, :] - C[None, :, :]) ** 2).sum(-1)                  # n x cells
        r, c = linear_sum_assignment(cost)
        order[c] = r
    else:
        raise ValueError(kind)
    return order, cols, rows


@lru_cache(maxsize=1)
def _thumbs():
    meta = va.load()[0]
    return [Image.open(p).convert("RGB") for p in meta.thumb]


def render_grid(order, cols, rows, cell=64, selected=None, neighbours=None, visible=None, pad=3):
    """Draw the grid. selected: item idx (dark border); neighbours: list of idx (orange border + rank);
    visible: boolean array - items that are False are faded (used by industry/tier filters and search)."""
    th = _thumbs(); W, H = cols * cell, rows * cell
    img = Image.new("RGB", (W, H), (245, 246, 248)); d = ImageDraw.Draw(img)
    rank = {int(j): r + 1 for r, j in enumerate(neighbours if neighbours is not None else [])}
    for c, i in enumerate(order):
        if i < 0: continue
        x, y = (c % cols) * cell, (c // cols) * cell
        t = th[i].resize((cell - 2 * pad, cell - 2 * pad), Image.LANCZOS)
        if visible is not None and not visible[i]:
            t = Image.blend(t, Image.new("RGB", t.size, (245, 246, 248)), 0.8)
        img.paste(t, (x + pad, y + pad))
        if i == selected:
            d.rectangle([x + 1, y + 1, x + cell - 2, y + cell - 2], outline=(20, 20, 20), width=4)
        elif i in rank:
            d.rectangle([x + 1, y + 1, x + cell - 2, y + cell - 2], outline=(255, 120, 0), width=3)
            d.rectangle([x + 2, y + 2, x + 17, y + 15], fill=(255, 120, 0)); d.text((x + 6, y + 3), str(rank[i]), fill="white")
    return img


def cell_to_item(x, y, order, cols, cell=64):
    """Pixel (x, y) in the rendered grid -> item index (or None)."""
    c = int(y // cell) * cols + int(x // cell)
    return int(order[c]) if 0 <= c < len(order) and order[c] >= 0 else None


def grid_quality(order, cols, rows, space="combined"):
    """Mean cosine similarity between horizontally/vertically adjacent cells (higher = smoother grid)."""
    S = va.sim(space); vals = []
    for c, i in enumerate(order):
        if i < 0: continue
        for nb in ([c + 1] if (c + 1) % cols else []) + [c + cols]:
            if nb < len(order) and order[nb] >= 0: vals.append(S[i, order[nb]])
    return float(np.mean(vals))


if __name__ == "__main__":
    import os
    os.makedirs("outputs", exist_ok=True)
    for k in ARRANGEMENTS:
        o, c, r = arrange(k)
        render_grid(o, c, r).save(f"outputs/grid_{k}.png")
        print(f"{k:11s} neighbour-similarity {grid_quality(o, c, r):.3f}  -> outputs/grid_{k}.png")
