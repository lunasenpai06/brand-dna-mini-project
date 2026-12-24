# 3-minute showcase video — script & shot list (≈ 3:00)
Tip: pre-select a brand by launching with `BRAND_DNA_DEFAULT_BRAND=Ferrari`, screen-record at 1080p, record voice-over separately (~420 words at a calm pace).

| Time | On screen | Say |
|---|---|---|
| 0:00–0:15 | Title card + `outputs/fig_arrangements.png` | "Brands compete on how they look. Brand DNA asks: do brands in the same industry or tier share a visual language — and what makes two logos look alike?" |
| 0:15–0:35 | `data/demo_logos/` folder → contact sheet → `metadata.csv` | "1,277 logos from the Simple Icons collection, CC0 artwork, across tech, cars and related industries. Each has an industry and its official colour. I standardised every logo onto a 256-pixel white canvas." |
| 0:35–1:00 | Terminal: `python run_native.py pipeline` (sped up) → show `features/` | "Three feature types: a colour histogram, HOG shape features, and 13 design descriptors, combined into one vector. Similarity is cosine similarity. Features are cached, so the apps load instantly." |
| 1:00–1:35 | Gradio app: switch **Original → Random → Similarity**; point at the neighbour-similarity number | "Original order is no better than random — 0.21 versus 0.18. The similarity arrangement scores 0.62: reds gather down the left, blues across the top, blacks bottom right. Colour organises the whole map." |
| 1:35–2:00 | Click Ferrari → gallery → switch feature space Colour → Shape → Design (show the 'same brand, different feature spaces' table, now with each brand's industry) | "Click a brand and its look-alikes light up. For Ferrari, colour finds Reebok and easyJet; shape finds Fitbit and Wipro; design finds MSI and Strava. Colour and shape neighbour lists overlap by under 1 percent." |
| 2:00–2:12 | Tick 'only other industries' → Beats by Dre / Pinterest | "Look-alikes cross industries: Target and AirAsia, both round red logos." |
| 2:12–2:22 | Filters: tier = luxury; `fig_colour_family.png` | "Luxury skews black, grey and white — 54 percent versus 18 for mass brands — but with 13 luxury brands that is a hypothesis." |
| 2:22–2:50 | **Logo checker tab**: upload a draft logo, pick Automotive → verdict, table, closest brands, bar chart | "The practical use: a marketer uploads a draft logo and picks an industry. Three answers: Brand DNA — what makes it recognisable; competitive intelligence — who it looks like, here Audi, and that shape is the crowded cue; and strategic insights — how to differentiate, like changing the outline or moving to a less-used colour family." |
| 2:50–3:00 | Streamlit app 3 s, then URLs | "Same analysis in Streamlit. Code, report and README are on GitHub. Thanks!" |

Upload to YouTube (public or unlisted), then paste the URL into README.md and the report (top of page 1).
