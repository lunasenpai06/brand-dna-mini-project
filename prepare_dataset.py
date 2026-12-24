"""
Stage 1 - PREPARE.  Read a brands CSV, render every logo to a standard 256x256 white-background PNG,
make 96px thumbnails, assign stable IDs, and write metadata.csv.

Input CSV columns (minimum): brand, industry, tier, logo_file
Optional columns:            hex (official brand colour), source, licence, brand_id
Logo files may be SVG (rendered with cairosvg; filled with `hex` if given) or PNG/JPG/WEBP.

Usage:
    python prepare_dataset.py                          # uses data/brands.csv if it exists, else data/brands_demo.csv
    python prepare_dataset.py --csv data/brands.csv
"""
import argparse, colorsys, io, os, re, unicodedata
import numpy as np, pandas as pd
from PIL import Image

SIZE, THUMB, PAD = 256, 96, 0.14      # canvas px, thumbnail px, padding fraction around the logo


def slugify(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def load_logo(path, hexcol=None):
    """Return an RGB PIL image on a white background, whatever the input format."""
    if path.lower().endswith(".svg"):
        import cairosvg
        svg = open(path, encoding="utf-8").read()
        if hexcol and "fill=" not in svg.split(">")[0]:          # Simple Icons SVGs have no fill -> black
            svg = svg.replace("<svg ", f'<svg fill="{hexcol}" ', 1)
        png = cairosvg.svg2png(bytestring=svg.encode(), output_width=1024)
        im = Image.open(io.BytesIO(png))
    else:
        im = Image.open(path)
    im = im.convert("RGBA")
    bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
    return Image.alpha_composite(bg, im).convert("RGB")


def standardise(im):
    """Crop to ink bounding box, pad, centre on a square white canvas. Returns (image, original bbox aspect)."""
    a = np.asarray(im).astype(int)
    ink = (255 * 3 - a.sum(2)) > 60                               # anything noticeably non-white
    ys, xs = np.where(ink)
    if len(xs) == 0:
        return im.resize((SIZE, SIZE)), 1.0
    box = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
    crop = im.crop(box)
    w, h = crop.size
    inner = int(SIZE * (1 - 2 * PAD))
    s = inner / max(w, h)
    crop = crop.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)
    canvas = Image.new("RGB", (SIZE, SIZE), "white")
    canvas.paste(crop, ((SIZE - crop.size[0]) // 2, (SIZE - crop.size[1]) // 2))
    return canvas, w / h


def dominant_hex(im):
    """Most common quantised colour among ink pixels (used when no official hex is supplied)."""
    a = np.asarray(im).reshape(-1, 3)
    a = a[(765 - a.sum(1)) > 60]
    if len(a) == 0:
        return "#000000"
    q = (a // 32) * 32 + 16
    vals, cnt = np.unique(q, axis=0, return_counts=True)
    r, g, b = vals[cnt.argmax()]
    return "#%02X%02X%02X" % (r, g, b)


def main(csv_path):
    df = pd.read_csv(csv_path)
    for c in ["brand", "industry", "tier", "logo_file"]:
        assert c in df.columns, f"{csv_path} needs a '{c}' column"
    os.makedirs("data/processed", exist_ok=True); os.makedirs("data/thumbs", exist_ok=True)
    rows, used = [], set()
    for i, r in df.reset_index(drop=True).iterrows():
        bid = r.get("brand_id") if isinstance(r.get("brand_id"), str) else slugify(r["brand"])
        if bid in used: bid = f"{bid}-{i}"
        used.add(bid)
        hexcol = r["hex"] if isinstance(r.get("hex"), str) else None
        if hexcol and sum(int(hexcol[j:j + 2], 16) for j in (1, 3, 5)) > 690:   # white brand colour would vanish on white
            hexcol = "#000000"
        try:
            im = load_logo(r["logo_file"], hexcol)
        except Exception as e:
            print(f"  skipped {r['brand']}: {e}"); continue
        std, aspect = standardise(im)
        std.save(f"data/processed/{bid}.png"); std.resize((THUMB, THUMB), Image.LANCZOS).save(f"data/thumbs/{bid}.png")
        rows.append(dict(idx=len(rows), brand_id=bid, brand=r["brand"], industry=r["industry"], tier=r["tier"],
                         hex=(hexcol or dominant_hex(std)).upper(), aspect=round(aspect, 3),
                         image=f"data/processed/{bid}.png", thumb=f"data/thumbs/{bid}.png",
                         source=r.get("source", ""), licence=r.get("licence", "")))
    out = pd.DataFrame(rows)
    out.to_csv("metadata.csv", index=False)
    print(f"{len(out)} logos prepared -> metadata.csv, data/processed/, data/thumbs/")
    print(out.groupby("industry").size().to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/brands.csv" if os.path.exists("data/brands.csv") else "data/brands_demo.csv")
    main(ap.parse_args().csv)
