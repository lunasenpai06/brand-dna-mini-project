---
title: "Brand DNA: What 1,277 Logos Reveal About Visual Identity"
subtitle: "Visual Data Exploration Report · Visual Intelligence Studio mini project · Dec 2026"
author: "Trisha Saini"
---

**Code:** [GitHub URL] · **3-minute video:** [YouTube URL]

## 1. Introduction and motivation

Brands compete on how they look. I wanted to know whether brands in the same industry, or in the same market tier (luxury vs. mass), also share a *visual language*, and which visual cue actually makes two logos "look alike": colour, shape, or overall design. I built **Brand DNA**, an interactive explorer that turns logos into numeric representations, compares them, arranges them on a grid and lets a user click a brand to see its visual look-alikes. It also answers a marketer's three questions: *what makes a brand visually recognisable (Brand DNA), how does it compare with competitors (competitive intelligence), and how can it differentiate (strategic insights)?* This is Option B of the brief: I constructed my own dataset and my own visual representation.

## 2. Dataset

**Source.** The artwork comes from the *Simple Icons* collection (CC0-1.0, https://simpleicons.org, npm package `simple-icons`; v16.41.0, plus older releases 9.21-13.21 for 19 brands that were later removed). I wrote two target lists (about 1,400 brands in total) and kept the **1,277** that Simple Icons contains. The set is deliberately focused on technology and vehicles, with related industries added so that each industry has enough brands to compare: Software & Dev Tools (366), Internet & Social (160), Hardware & Electronics (128), AI & Data (125), Fintech & Crypto (112), Gaming (102), Mobility & Transport (84), Operating Systems (74), Automotive (69), Technology (23), and a small leftover group of Fashion (13), Lifestyle (11), Food & Beverage (9) and Luxury (1). Most luxury-fashion, beauty and food brands (Chanel, Gucci, Prada and others) are no longer in the collection.

**Metadata.** Each item has a stable ID, name, official brand colour (hex), and two labels I assigned myself: *industry* and *tier*. Both are subjective judgements. Tier (luxury / premium / mass) is only rated for the 126 cars, fashion and luxury brands (luxury 13, premium 25, mass 88); the other 1,151 are marked "unrated", and every tier test below uses the rated brands only.

**Preprocessing.** Each SVG is rendered in the brand's official colour (white brand colours are drawn black), cropped to its ink bounding box, padded by 14% and centred on a 256 × 256 white canvas, with 96 px thumbnails for the grid. Licensing: the artwork is CC0, but the brands are trademarks of their owners, so this is an educational use only.

## 3. Visualisation and methods

Every logo is converted into three feature blocks, each L2-normalised so that **cosine similarity** is the single similarity measure:

| Block | What it captures | Dimension |
|---|---|---|
| **Colour** | HSV histogram (12 hue × 3 saturation × 3 value) of ink pixels, square-rooted | 108 |
| **Shape** | Histogram of Oriented Gradients on a 128 px greyscale copy | 1,764 |
| **Design** | 13 interpretable descriptors (ink ratio, aspect ratio, left-right and top-bottom symmetry, edge density, number of parts, hue/saturation/value, ...), z-scored | 13 |
| **Combined** | Weighted concatenation (1.0 / 1.0 / 0.7), L2-normalised | 1,885 |

A CLIP ViT-B/32 option is implemented (`extract_features.py --clip`) but could not be run in my environment, so **all results below use the classical features**. Features are cached (`embeddings.npy`, `features/*.npy`) and both apps load the cache.

**Arrangements.** *Original* (dataset order), *random* (seeded), *similarity* (a 2-D t-SNE map of the chosen feature space, then each logo is assigned to its own grid cell by optimal Jonker-Volgenant assignment), plus *grouped by industry* and *brand-colour hue*. To compare grids numerically I use **neighbour-similarity**: the mean cosine similarity between horizontally and vertically adjacent cells.

**Applications.** A native Python CLI, a Gradio app (click a logo to select it) and a Streamlit app share one analysis core (`visual_analysis.py`, `grid_generator.py`, `explorer.py`). Both let the user switch arrangement and feature space, filter by industry/tier, search, retrieve the *k* nearest brands (optionally only from other industries) and compare colour palettes. A second tab, the **logo checker**, turns an uploaded draft logo into a three-part brand-strategy report (section 5).

## 4. Experiments

![**Figure 1.** The same 1,277 logos in three arrangements (combined features). Neighbour-similarity is the mean cosine similarity of adjacent cells.](../outputs/fig_arrangements.png){width=6.4in}

| Arrangement | Original | Random | Similarity | Industry | Hue |
|---|---|---|---|---|---|
| Neighbour-similarity | 0.206 | 0.182 | **0.622** | 0.318 | 0.428 |

The original order is no better than random (0.206 vs 0.182), so the dataset order carries no visual structure. The similarity grid is more than three times smoother than random. Grouping by industry (0.318) is much *less* smooth than grouping by colour (0.428), a first hint that industry is a weak visual signal.

I then compared feature spaces. Within each space I tested (i) whether brands of the same industry are more similar than brands of different industries (permutation test, 2,000 shuffles), and (ii) whether the industry of a brand can be predicted from its 5 nearest neighbours (leave-one-out k-NN, compared with a majority-class baseline).

| Space | Industry: within − between cosine (p) | Industry k-NN acc. (baseline 0.29) | Same-industry share of top-5 (chance 0.14) |
|---|---|---|---|
| Colour | 0.003 (p = 0.11) | 0.19 | 0.18 |
| Shape | 0.014 (p = 0.0005) | 0.22 | 0.18 |
| Design | 0.039 (p = 0.0005) | 0.24 | 0.20 |
| Combined | 0.014 (p = 0.0005) | 0.21 | 0.19 |

Among the larger industries, automotive is the most cohesive (mean within-industry combined cosine 0.222 against 0.183 for all pairs; in design space alone +0.09), and fintech & crypto the least (0.187).

## 5. Observations, discoveries and the four questions

**Q1. What did I discover?**
*(a) Industry is only weakly visible.* Same-industry brands are slightly but significantly more alike than chance in shape and design space, yet k-NN never beats the majority-class baseline, and only 19% of a logo's five nearest neighbours share its industry (14% expected by chance). *(b) Colour organises the whole map.* In the similarity grid reds gather down the left edge, blues and teals across the top and black and grey logos along the bottom right; the combined similarity correlates 0.77 with colour similarity but only 0.49 with shape similarity. *(c) Look-alikes cross industries.* The most similar cross-industry pairs are Target and AirAsia (0.97, both round red logos), OKX and IFTTT (0.96, black blocky wordmarks) and Canva and Xero (0.96, a cyan disc with a white wordmark) (Figure 3). *(d) Cars share a look.* Automotive is the most visually cohesive large industry (see section 4), mainly through design features. *(e) Luxury looks different, with caveats.* Among the 126 brands with a tier label, black/grey/white logos make up 7 of 13 luxury brands (54%) and 14 of 25 premium brands (56%) but only 16 of 88 mass brands (18%; luxury vs. mass Fisher exact p = 0.009), and no luxury brand is yellow or green. In shape space, 29% of the five nearest tier-labelled neighbours of a luxury brand are also luxury, against a base rate of 10% (permutation p = 0.002): Lamborghini and the Ritz-Carlton lion land close together, as do Bentley and Aston Martin. These two luxury tests were chosen *after* exploring the data and n = 13, so I treat them as hypotheses rather than established results. Within automotive alone, luxury marques were **not** separable from the rest (permutation p = 0.43; k-NN 0.83 vs. baseline 0.84).

**Q2. What changed when I visualised the data differently?** Almost everything. For Ferrari (Figure 2) the nearest brands are Taobao, NetBSD, Reebok, Godox and easyJet in colour space, Fitbit, Wipro, Metabase, Ren'Py and IOTA in shape space, and MSI, CrewAI, Firebase, Homebrew and Strava in design space. Over all brands, the top-5 neighbour lists from colour and from shape overlap by under 1%, and their pairwise similarities are uncorrelated (r ≈ 0.00): colour and shape are independent ways of being "similar". The combined space inherits more from colour (26% top-5 overlap) and design (24%) than from shape (7%). Arrangement matters too: the same logos look like noise in raster order but form clear colour regions in similarity order.

![**Figure 2.** Ferrari's nearest brands in four feature spaces: each row is a different notion of similarity.](../outputs/fig_feature_spaces.png){width=4.4in}

**Q3. What surprised me?** (i) Flat single-colour logos make colour-only similarity saturate: Ferrari, Taobao, Reebok, easyJet and Godox all score cosine 1.000 in colour space, because a colour histogram cannot rank within a hue family. (ii) My first run, on the original 168 logos, reported a similarity of exactly 1.000 between Jaguar and Sony. Both rendered as blank images: their official hex colour in the source is white, so the logos vanished on a white canvas. Extreme similarity scores are a good bug detector; I now draw white brand colours in black. (iii) Scaling up from 168 to 1,277 brands and from 5 to 14 industries did not make industry any easier to see: the same-industry share of nearest neighbours stayed only about 4 points above chance.

![**Figure 3.** The most similar cross-industry pairs (combined features): they mostly share a hue and a basic outline.](../outputs/fig_cross_industry_pairs.png){width=6in}

**Q4. What did I learn?** Which representation you choose *is* the finding: colour, shape and design give almost unrelated neighbours, so "similar" has no single meaning. Statistical significance and usefulness are different things: industry shows a significant but tiny shift in average similarity while still being unpredictable from neighbours. Sanity-checking extreme values, looking at the images (a contact sheet found the bug), and using a baseline for every accuracy number mattered more than any model choice. Visual intelligence here is good at *surface* similarity (colour, outline, complexity) and says nothing about *meaning*.

**Application: from "who looks like whom" to brand strategy.** A marketer's questions are: what makes this brand visually recognisable (*Brand DNA*), how does it compare with competitors (*competitive intelligence*), and how can it differentiate (*strategic insights*)? The logo checker (`distinctiveness.py`, `brand_strategy.py`, tab "Logo checker" in both apps, `run_native.py check`) answers all three for any draft logo and target industry. (1) *Brand DNA:* seven interpretable descriptors (ink fill, symmetry, detail, number of parts, width/height, saturation, brightness) are turned into percentiles among the industry's brands; traits beyond the 80th or 20th percentile are the logo's signature. (2) *Competitive intelligence:* the closest competitors in each feature space and a score, "more distinct than X% of existing brands", where X is the share of existing brands whose own nearest in-industry neighbour is at least as similar as the draft's nearest brand. (3) *Strategic insights:* transparent rules over (1) and (2), such as "colour is crowded, the least-used family is Y", "shape is the most crowded cue, redesign it first" or "against Audi the draft shares a symmetric, single-part, light mark". Leave-one-out scoring of every brand as a hypothetical new entrant gives a median of about 50% (as expected from a percentile) and highlights crowded corners: in automotive, Mercedes-Benz and Acura (0.89 to each other) and Mazda (0.85 to Mercedes-Benz) score 0-3%, while Lucid, Rolls-Royce and Opel score 97-100%. A synthetic green triangle "stands out" in automotive (93%, closest Aston Martin at 0.43) and in software tools (87%, closest JUnit5 at 0.61), where green is used by only 9% of brands. A red pill-shaped draft is only "typical" in automotive (49%, closest Audi at 0.74): shape is the crowded cue (23%) while colour (52%) and design (54%) are not, and the report suggests changing the outline or one of the traits it shares with Audi. Caveats: it measures visual similarity only, against this dataset (not the market); the recommendations are rule-based readings of the numbers, not causal claims; industries with fewer than 10 brands are flagged as unreliable.

![**Figure 4.** Colour family of the brand colour by tier (left, rated brands) and the ten largest industries (right).](../outputs/fig_colour_family.png){width=5.6in}

## 6. Limitations and next steps

- **Dataset.** Simple Icons holds simplified, mostly single-colour marks and is technology-heavy (about 1,100 of 1,277 brands), with almost no fashion, beauty or food brands, so the original question about luxury *fashion* could not be tested. Only 13 luxury brands, mostly cars.
- **Labels** for industry and tier are my own subjective judgements; tier is rated for only 126 brands, and some industries (Technology, Fashion, Lifestyle, Food & Beverage, Luxury) are tiny leftovers of the first, smaller dataset.
- **Features** are low-level. CLIP embeddings (code included, not run) would add semantic similarity and may reduce the dominance of colour; I would compare CLIP against the three classical spaces and test whether CLIP separates industries better.
- **Statistics.** Several tests were run on one sample; p-values are uncorrected and exploratory. t-SNE was run with one seed.
- **Next steps:** add real fashion, beauty and luxury logos (a helper script is included), add a wordmark/symbol/combination label, and scale towards 10,000 logos.

## 7. AI and collaboration disclosure

| Tool | How it was used | What was checked or modified |
|---|---|---|
| Claude (Anthropic) | Wrote the Python pipeline and both apps, curated the brand list and industry/tier labels, ran the analysis and drafted this report. | [Student to complete: what you personally ran, checked, changed or rejected.] Automated checks: contact sheet of the first 168 logos (found the white-logo bug), headless tests of both apps, click-to-brand mapping check on every grid cell (original 168-logo set), all numbers regenerated from `visual_analysis.py`. |

**Collaborators:** [Name(s) and discipline(s), or "none"]. **My individual contribution:** [specific code, visualisation, experiments and analysis completed by you].

## References

Dalal, N. & Triggs, B. (2005). Histograms of Oriented Gradients for Human Detection. *CVPR*. · van der Maaten, L. & Hinton, G. (2008). Visualizing Data using t-SNE. *JMLR*. · Radford, A. et al. (2021). Learning Transferable Visual Models From Natural Language Supervision (CLIP). *ICML*. · Simple Icons, https://simpleicons.org (CC0-1.0 artwork; brand names and marks are trademarks of their owners).
