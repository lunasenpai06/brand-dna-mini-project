"""
Stage 2 - REPRESENT.  Turn every standardised logo into numeric feature vectors and cache them.

Feature blocks (each is L2-normalised so that cosine similarity is well defined):
  colour  : 108-d HSV histogram (12 hue x 3 sat x 3 val) over ink pixels only, Hellinger-transformed (sqrt)
  shape   : HOG (9 orientations, 16px cells, 2x2 blocks) on a 128x128 greyscale version
  design  : 13 interpretable descriptors (ink ratio, aspect, L/R + T/B symmetry, edge density,
            number of connected parts, hue (cos,sin), saturation, value, ...), z-scored across brands
  clip    : OPTIONAL 512-d CLIP ViT-B/32 image embedding (needs torch + transformers + internet for weights)
  combined: weighted concatenation of the blocks above, L2-normalised -> saved as embeddings.npy

Usage:
    python extract_features.py              # colour + shape + design (+ clip if --clip)
    python extract_features.py --clip       # also run CLIP (first run downloads ~600 MB of weights)
"""
import argparse, colorsys, json, os
import cv2, numpy as np, pandas as pd
from PIL import Image
from skimage.feature import hog

DEFAULT_WEIGHTS = dict(colour=1.0, shape=1.0, design=0.7, clip=1.5)


def l2(x, eps=1e-9):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + eps)


def ink_mask(rgb, thr=60):
    return (765 - rgb.astype(int).sum(2)) > thr


def colour_hist(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)                    # H 0-179, S 0-255, V 0-255
    m = ink_mask(rgb)
    if m.sum() == 0: return np.zeros(108)
    h, s, v = [hsv[..., c][m].astype(int) for c in range(3)]
    hb = np.minimum(h * 12 // 180, 11); sb = np.minimum(s * 3 // 256, 2); vb = np.minimum(v * 3 // 256, 2)
    hist = np.bincount((hb * 9 + sb * 3 + vb).astype(int), minlength=108).astype(float)
    return np.sqrt(hist / hist.sum())


def hog_feat(rgb):
    g = cv2.cvtColor(cv2.resize(rgb, (128, 128), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    return hog(g, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2), block_norm="L2-Hys")


def design_desc(rgb, aspect, hexcol):
    g = cv2.resize(rgb, (128, 128), interpolation=cv2.INTER_AREA)
    m = ink_mask(g); n = m.sum() + 1e-9
    iou = lambda a, b: (a & b).sum() / ((a | b).sum() + 1e-9)
    edges = cv2.Canny(cv2.cvtColor(g, cv2.COLOR_RGB2GRAY), 80, 160)
    ncomp = cv2.connectedComponents(m.astype(np.uint8), connectivity=8)[0] - 1
    r, gg, b = [int(hexcol[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    h, s, v = colorsys.rgb_to_hsv(r, gg, b)
    ys, xs = np.where(m)
    spread = (xs.std() + ys.std()) / 128 if len(xs) else 0
    return np.array([m.mean(), np.log(aspect), iou(m, m[:, ::-1]), iou(m, m[::-1, :]), edges.mean() / 255,
                     np.log1p(ncomp), s * np.cos(2 * np.pi * h), s * np.sin(2 * np.pi * h), s, v, spread,
                     (edges > 0).sum() / n, abs(xs.mean() - 64) / 64 if len(xs) else 0])


def clip_feats(paths, batch=32):
    import torch
    from transformers import CLIPModel, CLIPProcessor
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").eval()
    proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    out = []
    with torch.no_grad():
        for i in range(0, len(paths), batch):
            ims = [Image.open(p).convert("RGB") for p in paths[i:i + batch]]
            out.append(model.get_image_features(**proc(images=ims, return_tensors="pt")).numpy())
    return np.vstack(out)


def main(use_clip, weights):
    meta = pd.read_csv("metadata.csv")
    imgs = [np.asarray(Image.open(p).convert("RGB")) for p in meta.image]
    os.makedirs("features", exist_ok=True)
    for f in os.listdir("features"):                      # projections cached from older features are now stale
        if f.startswith("proj_"): os.remove(os.path.join("features", f))
    blocks = {}
    blocks["colour"] = l2(np.array([colour_hist(x) for x in imgs]))
    blocks["shape"] = l2(np.array([hog_feat(x) for x in imgs]))
    d = np.array([design_desc(x, a, h) for x, a, h in zip(imgs, meta.aspect, meta.hex)])
    np.save("features/design_raw.npy", d.astype(np.float32))                   # raw descriptors (brand_strategy.py)
    np.savez("features/design_stats.npz", mean=d.mean(0), std=d.std(0))      # reused by distinctiveness.py for new logos
    blocks["design"] = l2((d - d.mean(0)) / (d.std(0) + 1e-9))
    if use_clip:
        blocks["clip"] = l2(clip_feats(list(meta.image)))
    for k, v in blocks.items():
        np.save(f"features/{k}.npy", v.astype(np.float32))
    w = {k: weights[k] for k in blocks}
    comb = l2(np.hstack([w[k] * blocks[k] for k in blocks]))
    np.save("embeddings.npy", comb.astype(np.float32))
    json.dump(dict(blocks={k: int(v.shape[1]) for k, v in blocks.items()}, weights=w, n=len(meta)),
              open("features/info.json", "w"), indent=1)
    print("saved:", {k: v.shape for k, v in blocks.items()}, "+ combined", comb.shape, "weights", w)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", action="store_true", help="also compute CLIP embeddings")
    a = ap.parse_args()
    main(a.clip, DEFAULT_WEIGHTS)
