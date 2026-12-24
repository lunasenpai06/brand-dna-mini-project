"""Extra statistics quoted in the report (run: python extra_analysis.py -> outputs/extra_analysis.txt)."""
import os
import numpy as np
from scipy.stats import fisher_exact
import visual_analysis as va
from make_figures import colour_family

meta, feats = va.load(); n = len(meta); iu = np.triu_indices(n, 1); lines = []
P = lambda s: (lines.append(s), print(s))
S = {k: va.sim(k)[iu] for k in feats}
P("Correlation of pairwise cosine similarities:")
P("  combined vs " + ", ".join(f"{k} {np.corrcoef(S['combined'], S[k])[0, 1]:.2f}" for k in ["colour", "shape", "design"]))
P("  colour-shape %.2f | colour-design %.2f | shape-design %.2f" % (np.corrcoef(S['colour'], S['shape'])[0, 1], np.corrcoef(S['colour'], S['design'])[0, 1], np.corrcoef(S['shape'], S['design'])[0, 1]))
ov = lambda a, b: np.mean([len(set(va.neighbours(i, 5, a)[0]) & set(va.neighbours(i, 5, b)[0])) / 5 for i in range(n)])
P("Mean top-5 neighbour overlap: colour-shape %.3f | combined-colour %.2f | combined-shape %.2f | combined-design %.2f" % (ov('colour', 'shape'), ov('combined', 'colour'), ov('combined', 'shape'), ov('combined', 'design')))
for sp in ["colour", "shape", "design", "combined"]:
    Sm = va.sim(sp).copy(); np.fill_diagonal(Sm, -9); nn = np.argsort(-Sm, 1)[:, :5]
    same = np.mean([(meta.industry.values[nn[i]] == meta.industry[i]).mean() for i in range(n)]); chance = (meta.industry.value_counts(normalize=True) ** 2).sum()
    P(f"Same-industry share of top-5 neighbours [{sp}]: {same:.3f} (chance {chance:.3f})")
rated = (meta.tier != "unrated").values; lux = (meta.tier == "luxury").values; rng = np.random.default_rng(0)
# luxury test uses only brands that have a tier label (cars, fashion, luxury): neighbours are searched among those 126 brands
ri = np.where(rated)[0]; lr = lux[ri]
Sm = va.sim("shape")[np.ix_(ri, ri)].copy(); np.fill_diagonal(Sm, -9); nn = np.argsort(-Sm, 1)[:, :5]
obs = np.mean([lr[nn[i]].mean() for i in np.where(lr)[0]])
null = [np.mean([p[nn[i]].mean() for i in np.where(p)[0]]) for p in (rng.permutation(lr) for _ in range(5000))]
P(f"Luxury share among top-5 SHAPE neighbours of luxury brands (among {len(ri)} tier-labelled brands): {obs:.3f} vs base rate {lr.mean():.3f}; permutation p = {(1 + (np.array(null) >= obs).sum()) / 5001:.4f}")
fam = meta.hex.map(colour_family) == "Black / grey / white"; mass = (meta.tier == "mass").values; prem = (meta.tier == "premium").values
t = [[(fam & lux).sum(), (~fam & lux).sum()], [(fam & mass).sum(), (~fam & mass).sum()]]
P(f"Black/grey/white: luxury {t[0][0]}/{lux.sum()} | premium {(fam & prem).sum()}/{prem.sum()} | mass {t[1][0]}/{mass.sum()} ; Fisher luxury vs mass p = {fisher_exact(t)[1]:.4f}")
os.makedirs("outputs", exist_ok=True); open("outputs/extra_analysis.txt", "w").write("\n".join(lines))
