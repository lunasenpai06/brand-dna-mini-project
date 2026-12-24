# 🧬 Brand DNA — an interactive visual-intelligence explorer for brand identity

**Visual AI · Visual Intelligence Studio mini project (Dec 2026) — Option B (own dataset)**
**Student:** Trisha Saini · [roll no.] · **Report:** [`report/Visual_Data_Exploration_Report.pdf`](report/Visual_Data_Exploration_Report.pdf) ([.docx](report/Visual_Data_Exploration_Report.docx), [.md](report/Visual_Data_Exploration_Report.md))
**3-minute showcase video:** [YouTube URL — add after upload] · **Repo:** [GitHub URL]

Brand DNA turns 1,277 brand logos (technology, vehicles and related industries) into feature vectors (colour, shape, design descriptors; optional CLIP), compares them with cosine similarity, arranges them on grids (original / random / similarity-based, plus industry and hue), and lets you click a brand to see its visual look-alikes. It answers three questions: **what makes a brand visually recognisable (Brand DNA), how it compares with competitors (competitive intelligence), and how it can differentiate (strategic insights).** It asks: *do brands in the same industry — or the same market tier — share a visual language, and which cue (colour, shape, design) makes two logos look alike?*

| Gradio app (click a logo) | Streamlit app |
|---|---|
| ![gradio](docs/screenshots/gradio_app_clicked.png) | ![streamlit](docs/screenshots/streamlit_app.png) |

| Arrangements | Feature spaces |
|---|---|
| ![arr](outputs/fig_arrangements.png) | ![spaces](outputs/fig_feature_spaces.png) |

### Key findings (details + statistics in the report)
- The similarity grid is ~3.4× smoother than random order (neighbour cosine 0.62 vs 0.18); the original dataset order is no better than random (0.21).
- **Colour and shape are independent notions of similarity:** their top-5 neighbour lists overlap by under 1%; the combined similarity is dominated by colour (r = 0.77) and design (0.74).
- Industry is only weakly visible: 19% of a logo's 5 nearest neighbours share its industry (14% by chance); k-NN never beats the majority baseline. Automotive is the most cohesive large industry.
- Luxury brands skew black/grey/white (54% vs 18% for mass brands, p = 0.009) and cluster in *shape* space (29% of a luxury brand's nearest tier-labelled neighbours are luxury vs 10% base rate). These two tests were exploratory, n = 13.
- **Logo checker:** upload a draft logo and an industry and see whether it stands out or sits in crowded territory (section 4b).

---
## 1. Dataset
| | |
|---|---|
| **Name / source** | *Simple Icons* brand-icon collection — https://simpleicons.org · npm package [`simple-icons`](https://www.npmjs.com/package/simple-icons) |
| **Version / subset** | v16.41.0, plus older releases (13.21.0, 11.14.0, 9.21.0) for 19 brands removed from later versions. 1,277 of ~1,400 target brands were available (`tools/collect_demo_logos.py` records the exact release per brand in `data/brands_demo.csv`). |
| **Metadata** | brand, industry (14 groups: Software & Dev Tools 366, Internet & Social 160, Hardware & Electronics 128, AI & Data 125, Fintech & Crypto 112, Gaming 102, Mobility & Transport 84, Operating Systems 74, Automotive 69, plus small leftovers), tier (luxury 13 / premium 25 / mass 88, rated only for cars, fashion and luxury; the other 1,151 are "unrated"), official colour hex — **industry and tier are my own subjective labels** (`data/curated_brands.txt`, `data/extra_demo_brands.txt`, `data/expansion_brands.txt`). |
| **Licence / attribution** | Icon artwork is **CC0-1.0**. The brand names and marks are trademarks of their owners; they are used here only for education/commentary. |
| **Redistribution** | CC0 SVGs are included in `data/demo_logos/`. If you add your own non-free logos (see §7) keep them out of public repos (`data/my_logos/` is git-ignored; also git-ignore `data/processed/` and `data/thumbs/`). |

**Preprocessing** (`prepare_dataset.py`): render SVG in the official brand colour (white brand colours → black), crop to ink bounding box, pad 14%, centre on a 256×256 white canvas, make 96 px thumbnails, assign stable slug IDs, write `metadata.csv`.

## 2. Setup (Python 3.10+; tested on 3.13)
```bash
git clone <your-repo-url> && cd brand-dna
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # cairosvg needs the Cairo library (macOS: brew install cairo; Ubuntu: apt install libcairo2)
```
## 3. Native Python implementation
```bash
python run_native.py pipeline                 # prepare -> features -> statistics -> grids -> report figures (≈10-15 min; the permutation tests and t-SNE are the slow part. Cached results are committed, so you only need this after changing the data)
python run_native.py similar "Ferrari" --space shape -k 8
python run_native.py grid --arrangement similarity --brand Ferrari --out outputs/ferrari.png
python run_native.py stats
```
or step by step: `python prepare_dataset.py && python extract_features.py && python visual_analysis.py && python grid_generator.py`.
Cached outputs (`metadata.csv`, `embeddings.npy`, `features/*.npy`) are committed, so the apps start instantly without re-extracting.

**Logo distinctiveness checker (from the CLI):** `python run_native.py check my_logo.png --industry Fashion` — see section 4b.

## 4. Gradio app
```bash
python app_gradio.py          # http://127.0.0.1:7860 — tab "Explore": click any logo; tab "Logo checker": upload a draft
```
## 5. Streamlit app
```bash
streamlit run app_streamlit.py   # http://localhost:8501
```
Both apps share `explorer.py` → `visual_analysis.py` + `grid_generator.py` (same data, features and analysis logic). Optional: `BRAND_DNA_DEFAULT_BRAND="Ferrari"` pre-selects a brand (useful for demos).

## 4b. Brand strategy checker — three questions for a logo
Upload a draft logo (PNG/JPG/WEBP/SVG), choose the industry you are entering (or an existing brand's logo to analyse it), and Brand DNA answers (`distinctiveness.py`, `brand_strategy.py`):
1. **Brand DNA — what makes it recognisable?** Its colour family and its *signature traits*: seven interpretable descriptors (ink fill, symmetry, detail, number of parts, width vs. height, saturation, brightness), each as a percentile among the industry's brands. Anything beyond the 80th/20th percentile is flagged as a signature.
2. **Competitive intelligence — how does it compare?** The closest competitors, the closest brand per cue (colour / shape / design), which cue is crowded, and the colour-family shares of the industry. The headline score is *"more distinct than X% of existing brands"*: X = share of existing brands whose own closest in-industry look-alike is at least as similar as the draft's closest brand. Verdicts: ≥75 *Stands out*, ≥40 *Typical for this industry*, otherwise *Crowded territory*; a combined similarity ≥0.85 triggers a near-duplicate warning.
3. **Strategic insights — how can it differentiate?** Rule-based recommendations computed from 1 and 2: is the colour crowded and which family is least used; which cue to redesign first; which traits it shares with its nearest look-alike; where a trait could be pushed to an extreme; which signature trait to keep.
- Industries with fewer than 10 brands are flagged as unreliable; a one-brand industry cannot be scored. **Visual similarity only, checked against this dataset — not legal or trademark advice, and the recommendations are rules over the numbers, not causal claims.**
- Command line: `python run_native.py check my_logo.png --industry Automotive`. Leave-one-out demo (`python extra_checker_demo.py` → `outputs/checker_leave_one_out.csv`): every brand scored as if it were a new entrant to its own industry.

## 6. Methods
| Step | What happens | File |
|---|---|---|
| Represent | **colour** 108-d HSV histogram of ink pixels (sqrt) · **shape** HOG (9 orient., 16 px cells) 1,764-d · **design** 13 interpretable descriptors (ink ratio, aspect, L/R & T/B symmetry, edge density, #parts, hue/sat/val, …) z-scored · **clip** optional 512-d CLIP ViT-B/32 · **combined** = weighted concat (1 / 1 / 0.7 [/ 1.5 for CLIP]) | `extract_features.py` |
| Compare | each block L2-normalised → **cosine similarity** = dot product; top-*k* neighbours, optionally only other industries | `visual_analysis.py` |
| Arrange | *original*, *random* (seeded), *similarity* (t-SNE map → optimal Jonker–Volgenant assignment to grid cells), *industry*, *hue*; quality = mean cosine of adjacent cells | `grid_generator.py` |
| Explore | click/select a brand, details, look-alike gallery, colour-palette comparison, cluster map, same brand across feature spaces, industry/tier filters, search | `explorer.py`, apps |
| Analyse | within-vs-between similarity + permutation test, leave-one-out k-NN vs majority baseline, k-means NMI, cross-industry look-alikes | `visual_analysis.py` |

**CLIP (optional):** `pip install torch transformers` then `python extract_features.py --clip` (first run downloads ~600 MB from Hugging Face). *The CLIP code path was written but could not be run in the sandbox used to build this project (no access to Hugging Face), so all reported results use colour + shape + design features. Test it before relying on it.*

## 7. Using your own logos (fashion, beauty, luxury, …)
Simple Icons has dropped most luxury-fashion/beauty brands. To add them: put logos in `data/my_logos/` and list them in `data/brands.csv` (columns in `data/brands_template.csv`; `hex` optional) — or try `python tools/fetch_logos_wikipedia.py` (**untested helper**, review its contact sheet `data/my_logos/_review.png`; mind licences). Then `python run_native.py pipeline`. `prepare_dataset.py` automatically prefers `data/brands.csv` over the demo set. After a new run, **re-check every number in the report** — they describe the 1,277-brand set.

## 8. Repository layout
```
prepare_dataset.py  extract_features.py  visual_analysis.py  grid_generator.py
distinctiveness.py  brand_strategy.py  explorer.py  app_gradio.py  app_streamlit.py  run_native.py  make_figures.py  extra_analysis.py  extra_checker_demo.py
data/   brands_demo.csv  curated_brands.txt  demo_logos/*.svg  processed/  thumbs/  brands_template.csv
tools/  collect_demo_logos.py  fetch_logos_wikipedia.py  build_report.py
report/ Visual_Data_Exploration_Report.{md,docx,pdf}      docs/  video_script.md  screenshots/
metadata.csv  embeddings.npy  features/  outputs/  requirements.txt
```

## 9. AI-use disclosure
| Tool | How it was used | What was checked or modified |
|---|---|---|
| Claude (Anthropic) | Wrote the pipeline, both apps, figure scripts and the first draft of the report; curated the brand list and industry/tier labels; ran the analysis. | **[Student: add what you personally ran, checked, changed or rejected before submitting.]** Checks already done: contact sheet of the first 168 logos (found logos rendered white-on-white), headless tests of both apps, a real-browser click test of the Gradio grid, click-to-cell mapping verified on every cell of the original 168-logo grid, all report numbers regenerated by `visual_analysis.py` / `make_figures.py`. Not verified: CLIP path, `tools/fetch_logos_wikipedia.py`. |

**Collaborators:** [Name(s) and discipline(s), or "none"] · **Nature of collaboration:** [e.g. dataset understanding, interface feedback] · **My individual contribution:** [specific code, visualisation, experiments and analysis completed by you]

## 10. References
Dalal & Triggs (2005) HOG · van der Maaten & Hinton (2008) t-SNE · Radford et al. (2021) CLIP · Simple Icons (CC0-1.0).
