"""
Native Python implementation (no web UI) - command-line version of the whole project.

    python run_native.py pipeline [--csv data/brands.csv] [--clip]   # prepare -> features -> stats -> grids -> figures
    python run_native.py similar "Ferrari" --space colour -k 8       # nearest brands in a feature space
    python run_native.py grid --arrangement similarity --space combined --brand Ferrari --out outputs/ferrari.png
    python run_native.py check my_logo.png --industry Fashion        # logo distinctiveness checker
    python run_native.py stats                                       # within/between similarity, kNN, cluster tables
"""
import argparse, os, sys


def cmd_pipeline(a):
    import prepare_dataset, extract_features
    csv = a.csv or ("data/brands.csv" if os.path.exists("data/brands.csv") else "data/brands_demo.csv")
    prepare_dataset.main(csv)
    extract_features.main(a.clip, extract_features.DEFAULT_WEIGHTS)
    import visual_analysis, grid_generator, make_figures
    os.system(f"{sys.executable} visual_analysis.py")
    os.system(f"{sys.executable} grid_generator.py")
    make_figures.main()


def cmd_similar(a):
    import explorer as ex, visual_analysis as va
    i = ex.idx_of(a.brand)
    if i is None: sys.exit(f"'{a.brand}' not found. Examples: {ex.brand_names()[:8]}")
    m = va.load()[0]; nb, sc = va.neighbours(i, a.k, a.space, a.other_industry)
    print(f"{a.brand} ({m.industry[i]}, {m.tier[i]}, {m.hex[i]}) - nearest in '{a.space}':")
    for r, (j, s) in enumerate(zip(nb, sc), 1):
        print(f"  {r:2d}. {m.brand[j]:<28s} {m.industry[j]:<16s} cos={s:.3f}")


def cmd_check(a):
    import distinctiveness as dn, explorer as ex
    import brand_strategy as bs
    L, res = dn.check(a.logo, a.industry); print(bs.report_md(L, res).replace("**", "")); m = ex.meta()
    print("\nClosest brands (combined):", ", ".join(f"{m.brand[i]} {s:.2f}" for i, s in res["spaces"]["combined"]["top"]))


def cmd_grid(a):
    import explorer as ex, visual_analysis as va, grid_generator as gg
    order, cols, rows = gg.arrange(a.arrangement, a.space)
    sel = ex.idx_of(a.brand) if a.brand else None
    nb = va.neighbours(sel, a.k, a.space)[0] if sel is not None else None
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    gg.render_grid(order, cols, rows, 64, sel, nb).save(a.out)
    print(f"saved {a.out}  (neighbour-similarity {gg.grid_quality(order, cols, rows, a.space):.3f})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("pipeline"); p.add_argument("--csv"); p.add_argument("--clip", action="store_true"); p.set_defaults(f=cmd_pipeline)
    p = sp.add_parser("similar"); p.add_argument("brand"); p.add_argument("--space", default="combined"); p.add_argument("-k", type=int, default=8)
    p.add_argument("--other-industry", action="store_true"); p.set_defaults(f=cmd_similar)
    p = sp.add_parser("grid"); p.add_argument("--arrangement", default="similarity"); p.add_argument("--space", default="combined")
    p.add_argument("--brand"); p.add_argument("-k", type=int, default=8); p.add_argument("--out", default="outputs/grid.png"); p.set_defaults(f=cmd_grid)
    p = sp.add_parser("check"); p.add_argument("logo"); p.add_argument("--industry", default="All industries"); p.set_defaults(f=cmd_check)
    p = sp.add_parser("stats"); p.set_defaults(f=lambda a: os.system(f"{sys.executable} visual_analysis.py"))
    a = ap.parse_args(); a.f(a)
