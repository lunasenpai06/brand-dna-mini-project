"""
OPTIONAL helper - fetch extra logos (e.g. the fashion / beauty / luxury brands that Simple Icons no longer has).

!! NOT TESTED in the build sandbox (Wikipedia was blocked there) - run it on your own machine and CHECK the result.
For every brand in data/curated_brands.txt that is not already in data/brands_demo.csv it asks the Wikipedia REST API
for the page's lead image (for company pages this is usually the infobox logo), downloads it to data/my_logos/,
and writes data/brands.csv = demo brands + the new ones. It also writes data/my_logos/_review.png: a contact sheet
so you can SEE which downloads are real logos. Delete wrong files + their CSV rows by hand.

Licence note: logos on Wikipedia are usually non-free / trademarked and used under fair use for education.
Do NOT commit data/my_logos/ to a public repo (it is in .gitignore) - give download instructions instead.
Usage: python tools/fetch_logos_wikipedia.py
"""
import csv, io, os, re, time, urllib.parse, urllib.request, json
from PIL import Image

UA = {"User-Agent": "BrandDNA-student-project/1.0 (educational; contact: your-email@example.com)"}
OUT = "data/my_logos"; os.makedirs(OUT, exist_ok=True)


def get(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=20).read()


def slug(s):
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


demo = list(csv.DictReader(open("data/brands_demo.csv", encoding="utf-8")))
have = {r["brand"].lower() for r in demo}
rows = []
for line in open("data/curated_brands.txt", encoding="utf-8"):
    if not line.strip() or line.startswith("#"): continue
    brand, industry, tier = [x.strip() for x in line.split("|")]
    if brand.lower() in have: continue
    try:
        j = json.loads(get("https://en.wikipedia.org/api/rest_v1/page/summary/" + urllib.parse.quote(brand.replace(" ", "_"))))
        src = (j.get("originalimage") or j.get("thumbnail") or {}).get("source")
        if not src: print("no image:", brand); continue
        ext = os.path.splitext(urllib.parse.urlparse(src).path)[1].lower() or ".png"
        path = f"{OUT}/{slug(brand)}{ext}"; open(path, "wb").write(get(src))
        rows.append(dict(brand_id=slug(brand), brand=brand, industry=industry, tier=tier, hex="", logo_file=path,
                         source="en.wikipedia.org lead image (verify it is the logo)", licence="Non-free logo, educational use; trademark of its owner"))
        print("ok:", brand); time.sleep(0.3)
    except Exception as e:
        print("failed:", brand, e)
allrows = demo + rows
with open("data/brands.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["brand_id", "brand", "industry", "tier", "hex", "logo_file", "source", "licence"], extrasaction="ignore")
    w.writeheader(); w.writerows(allrows)
# contact sheet for eyeballing
files = [r for r in rows if not r["logo_file"].endswith(".svg")]
if files:
    c, cols = 90, 12; sheet = Image.new("RGB", (cols * c, ((len(files) - 1) // cols + 1) * c), "white")
    for k, r in enumerate(files):
        try: im = Image.open(r["logo_file"]).convert("RGBA"); bg = Image.new("RGBA", im.size, "white"); im = Image.alpha_composite(bg, im).convert("RGB"); im.thumbnail((c - 6, c - 6)); sheet.paste(im, ((k % cols) * c + 3, (k // cols) * c + 3))
        except Exception: pass
    sheet.save(f"{OUT}/_review.png")
print(f"{len(rows)} new logos -> data/brands.csv. Review {OUT}/_review.png, then run: python run_native.py pipeline")
