"""
Streamlit explorer.   Launch:  streamlit run app_streamlit.py   (or:  python -m streamlit run app_streamlit.py)
Same data, features and analysis core as the Gradio app (explorer.py -> visual_analysis.py / grid_generator.py).
Tab "Explore": grid + look-alikes.   Tab "Logo checker": upload a draft logo and test how distinctive it is in an industry.
"""
import os, tempfile
import streamlit as st
import explorer as ex
import grid_generator as gg
import visual_analysis as va

st.set_page_config(page_title="Brand DNA", page_icon="🧬", layout="wide")
st.title("🧬 Brand DNA")
st.caption("How do brands look alike - and will a new logo stand out?")


def show(img, **kw):
    """st.image that works on both new (width='stretch') and older Streamlit versions."""
    try:
        st.image(img, width="stretch", **kw)
    except TypeError:
        st.image(img, use_container_width=True, **kw)


with st.sidebar:
    st.header("Controls (Explore tab)")
    arr = st.radio("Grid arrangement", list(gg.ARRANGEMENTS), index=2, format_func=gg.ARRANGEMENTS.get)
    space = st.selectbox("Feature space / similarity", va.spaces(), format_func=lambda s: va.SPACE_LABELS[s])
    _names = [None] + ex.brand_names()
    brand = st.selectbox("Selected brand", _names, index=_names.index(ex.DEFAULT_BRAND) if ex.DEFAULT_BRAND in _names else 0,
                         format_func=lambda b: "— none —" if b is None else b)
    k = st.slider("Number of similar brands", 3, 16, 8)
    other = st.checkbox("Only look-alikes from OTHER industries")
    with st.expander("Filters"):
        inds = st.multiselect("Industries", ex.industries(), default=ex.industries())
        trs = st.multiselect("Tier", ex.tiers(), default=ex.tiers())
        search = st.text_input("Search brand name")

tab_explore, tab_check = st.tabs(["Explore", "Logo checker"])

with tab_explore:
    r = ex.explore(arr, space, inds, trs, search, k, brand, other)
    left, right = st.columns([3, 2])
    with left:
        show(r["grid"], caption=f"Grid neighbour-similarity {r['quality']:.3f} · showing {r['n_visible']} of {len(ex.meta())} brands "
                                "(black = selected, orange = look-alikes)")
    with right:
        st.markdown(r["detail"])
    if r["gallery"]:
        st.subheader("Most similar brands")
        cols = st.columns(min(8, len(r["gallery"])))
        for i, (img, cap) in enumerate(r["gallery"]):
            with cols[i % len(cols)]:
                show(img, caption=cap)
    c1, c2 = st.columns(2)
    with c1:
        if r["palette"] is not None: st.pyplot(r["palette"])
    with c2:
        st.pyplot(r["map"])
    if r["compare"]: st.markdown(r["compare"])

with tab_check:
    st.markdown("**Will your new logo stand out in the industry you're entering?** Upload a draft and choose the industry. "
                "You get three answers: **1 Brand DNA** (what makes it recognisable), **2 Competitive intelligence** (who it looks like) and **3 Strategic insights** (how to differentiate). *Visual similarity only, not legal advice.* SVGs without built-in colours are drawn black; upload a PNG to keep the colour.")
    cl, cr = st.columns([2, 3])
    with cl:
        up = st.file_uploader("Draft logo (PNG / JPG / WEBP / SVG)", type=["png", "jpg", "jpeg", "webp", "svg"])
        ind = st.selectbox("Target industry", ["All industries"] + ex.industries(), index=ex.industries().index("Automotive") + 1)
        run = st.button("Check distinctiveness", type="primary", disabled=up is None)
    if up is not None and run:
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "draft" + os.path.splitext(up.name)[1].lower()); open(p, "wb").write(up.getbuffer())
            try:
                md, prepared, gal, fig = ex.checker_outputs(p, ind)
            except Exception as e:
                st.error(f"Could not read that logo: {e}"); st.stop()
        with cl:
            show(prepared, caption="How the tool sees your logo (standardised)")
        with cr:
            st.markdown(md)
        st.subheader("Closest existing brands (combined similarity)")
        cols = st.columns(min(6, len(gal)))
        for i, (img, cap) in enumerate(gal):
            with cols[i % len(cols)]:
                show(img, caption=cap)
        if fig is not None: show(fig)
