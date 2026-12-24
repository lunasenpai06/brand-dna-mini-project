"""
Gradio explorer.   Launch:  python app_gradio.py      (opens http://127.0.0.1:7860)
Tab 1 "Explore": click any logo in the grid to select it; orange borders = its most similar brands.
Tab 2 "Logo checker": upload a draft logo + pick an industry -> is it distinctive or crowded?
"""
import gradio as gr
import explorer as ex
import visual_analysis as va
import grid_generator as gg

ARR = [(v, k) for k, v in gg.ARRANGEMENTS.items()]
SPACES = [(va.SPACE_LABELS[s], s) for s in va.spaces()]


def update(arr, space, inds, trs, search, k, brand, other):
    r = ex.explore(arr, space, inds, trs, search, int(k), brand, other)
    info = f"Grid neighbour-similarity: **{r['quality']:.3f}** (mean cosine of adjacent cells, higher = smoother) · showing {r['n_visible']} of {len(ex.meta())} brands"
    return r["grid"], info, r["detail"], r["gallery"], r["palette"], r["map"], r["compare"]


def on_click(arr, space, evt: gr.SelectData):
    i = ex.item_at(evt.index[0], evt.index[1], arr, space)
    return ex.meta().brand[i] if i is not None else gr.update()


def run_checker(path, industry):
    if not path:
        return "**Upload a logo first** (PNG, JPG, WEBP or SVG).", None, [], None
    try:
        return ex.checker_outputs(path, industry)
    except Exception as e:
        return f"Could not read that logo: `{e}`", None, [], None


with gr.Blocks(title="Brand DNA - Visual Intelligence Studio") as demo:
    gr.Markdown("# 🧬 Brand DNA\nHow do brands look alike - and will a new logo stand out?")
    with gr.Tabs():
        with gr.Tab("Explore"):
            gr.Markdown("Pick an arrangement and a feature space, then **click a logo**.")
            with gr.Row():
                with gr.Column(scale=3):
                    grid = gr.Image(label="Brand grid (click a logo)", interactive=False)
                    info = gr.Markdown()
                with gr.Column(scale=2):
                    arr = gr.Radio(ARR, value="similarity", label="Grid arrangement")
                    space = gr.Dropdown(SPACES, value="combined", label="Feature space / similarity")
                    brand = gr.Dropdown(ex.brand_names(), value=ex.DEFAULT_BRAND, label="Selected brand (or click the grid)", filterable=True)
                    k = gr.Slider(3, 16, value=8, step=1, label="Number of similar brands")
                    other = gr.Checkbox(label="Only look-alikes from OTHER industries")
                    with gr.Accordion("Filters", open=False):
                        inds = gr.CheckboxGroup(ex.industries(), value=ex.industries(), label="Industries")
                        trs = gr.CheckboxGroup(ex.tiers(), value=ex.tiers(), label="Tier")
                        search = gr.Textbox(label="Search brand name")
            detail = gr.Markdown()
            gallery = gr.Gallery(label="Most similar brands", columns=8, height=190, object_fit="contain")
            with gr.Row():
                palette = gr.Plot(label="Colour palette comparison")
                mapfig = gr.Plot(label="Cluster map")
            compare = gr.Markdown()
            controls = [arr, space, inds, trs, search, k, brand, other]
            outputs = [grid, info, detail, gallery, palette, mapfig, compare]
            for c in controls:                       # .change fires for user edits AND for clicks that set the brand
                c.change(update, controls, outputs)
            grid.select(on_click, [arr, space], brand)
            demo.load(update, controls, outputs)
        with gr.Tab("Logo checker"):
            gr.Markdown("**Will your new logo stand out in the industry you're entering?** Upload a draft, choose the industry and get three answers: "
                        "**1 Brand DNA** (what makes it recognisable), **2 Competitive intelligence** (who it looks like) and **3 Strategic insights** (how to differentiate). *Visual similarity only, not legal advice.* SVGs without built-in colours are drawn black; upload a PNG to keep the colour.")
            with gr.Row():
                with gr.Column(scale=2):
                    up = gr.File(label="Draft logo (PNG / JPG / WEBP / SVG)", file_types=[".png", ".jpg", ".jpeg", ".webp", ".svg"], type="filepath")
                    ind = gr.Dropdown(["All industries"] + ex.industries(), value="Automotive", label="Target industry")
                    go = gr.Button("Check distinctiveness", variant="primary")
                    prep_img = gr.Image(label="How the tool sees your logo (standardised)", interactive=False, height=200)
                with gr.Column(scale=3):
                    verdict = gr.Markdown()
            closest = gr.Gallery(label="Closest existing brands (combined similarity)", columns=6, height=190, object_fit="contain")
            bars = gr.Image(label="Left: which cue is crowded. Right: the logo's Brand DNA", interactive=False)
            go.click(run_checker, [up, ind], [verdict, prep_img, closest, bars], api_name="check_logo")

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft())
