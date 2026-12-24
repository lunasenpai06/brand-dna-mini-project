"""
Collect the DEMO logo set from the Simple Icons npm package (CC0-1.0 icon artwork).
Simple Icons has removed many brands over time (most luxury fashion / beauty),
so for each brand we take the newest release that still contains it.

Needs: node + npm on PATH.   Usage:  python tools/collect_demo_logos.py
Output: data/demo_logos/*.svg  and  data/brands_demo.csv
NOTE: the icon *artwork* is CC0, but the brands themselves are trademarks of their owners.
"""
import csv, json, os, re, shutil, subprocess, tarfile, tempfile, unicodedata

VERSIONS = ["16.41.0", "13.21.0", "11.14.0", "9.21.0", "7.20.0", "5.23.0", "3.13.0"]  # newest first
ALIASES = {"mercedes-benz": "mercedes", "ritz-carlton": "ritz carlton"}               # title differences
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def title_to_slug(t):
    t = t.lower().replace("+", "plus").replace(".", "dot").replace("&", "and")
    t = unicodedata.normalize("NFD", t)
    return re.sub(r"[^a-z0-9]", "", t)

def load_targets():
    rows = {}                                   # later files override earlier ones (same title -> new industry/tier)
    for f in ["curated_brands.txt", "extra_demo_brands.txt", "expansion_brands.txt"]:
        p = os.path.join(ROOT, "data", f)
        if not os.path.exists(p): continue
        for line in open(p, encoding="utf-8"):
            if line.strip() and not line.startswith("#"):
                t, ind, tier = [x.strip() for x in line.split("|")]
                rows[t.lower()] = (t, ind, tier) if t.lower() not in rows else (rows[t.lower()][0], ind, tier)
    return list(rows.values())

def main():
    tmp = tempfile.mkdtemp()
    pk = {}
    for v in VERSIONS:
        d = os.path.join(tmp, v); os.makedirs(d)
        subprocess.run(["npm", "pack", f"simple-icons@{v}", "--silent"], cwd=d, check=True, capture_output=True)
        tgz = [x for x in os.listdir(d) if x.endswith(".tgz")][0]
        tarfile.open(os.path.join(d, tgz)).extractall(d)
        pdir = os.path.join(d, "package")
        for c in ["data/simple-icons.json", "_data/simple-icons.json"]:
            if os.path.exists(os.path.join(pdir, c)):
                j = json.load(open(os.path.join(pdir, c), encoding="utf-8"))
                j = j["icons"] if isinstance(j, dict) else j
                pk[v] = (pdir, {x["title"].lower(): x for x in j})
    out = os.path.join(ROOT, "data", "demo_logos"); os.makedirs(out, exist_ok=True)
    rows, seen = [], set()
    for title, ind, tier in load_targets():
        key = ALIASES.get(title.lower(), title.lower())
        for v in VERSIONS:
            if v in pk and key in pk[v][1]:
                e = pk[v][1][key]; slug = e.get("slug") or title_to_slug(e["title"])
                src = os.path.join(pk[v][0], "icons", slug + ".svg")
                if not os.path.exists(src) or slug in seen: break
                shutil.copy(src, os.path.join(out, slug + ".svg")); seen.add(slug)
                rows.append(dict(brand_id=slug, brand=title, industry=ind, tier=tier, hex="#" + e["hex"],
                                 logo_file=f"data/demo_logos/{slug}.svg",
                                 source=f"simple-icons@{v} (npm)", licence="Icon artwork CC0-1.0; brand names/marks are trademarks of their owners"))
                break
    with open(os.path.join(ROOT, "data", "brands_demo.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(len(rows), "brands collected")

if __name__ == "__main__":
    main()
