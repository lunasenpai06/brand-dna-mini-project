"""
Stage 3/4 - COMPARE & ANALYSE.  Shared core used by the native CLI, the Gradio app and the Streamlit app.

Similarity method:  every feature space is L2-normalised, so  cos(a, b) = a . b  in [-1, 1].
Neighbours of brand i  = the k highest cosine scores in row i (excluding i itself).
Analysis helpers:   2-D projection (t-SNE / PCA / UMAP), k-means clusters, within-vs-between similarity
                    with a permutation test, leave-one-out k-NN label accuracy, cross-label look-alike pairs.

CLI:   python visual_analysis.py            # prints the full statistics table and saves outputs/analysis_summary.json
"""
import json, os
from functools import lru_cache
import numpy as np, pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

FAMILIES = ["Black / grey / white", "Red / orange", "Yellow / green", "Blue / purple"]


def colour_family(hexcol):
    """Coarse colour family of a brand colour (used for the colour-family figure and the logo checker)."""
    import colorsys
    r, g, b = [int(hexcol[i:i + 2], 16) / 255 for i in (1, 3, 5)]; h, s, v = colorsys.rgb_to_hsv(r, g, b); h *= 360
    if s < 0.2 or v < 0.2: return FAMILIES[0]
    if h < 50 or h >= 330: return FAMILIES[1]
    if h < 170: return FAMILIES[2]
    return FAMILIES[3]


SPACE_LABELS = {"combined": "Combined (colour + shape + design[+CLIP])", "colour": "Colour histogram",
                "shape": "Shape (HOG)", "design": "Design descriptors", "clip": "CLIP embedding"}


@lru_cache(maxsize=1)
def load():
    """Load cached metadata + features. Run prepare_dataset.py and extract_features.py first."""
    if not (os.path.exists("metadata.csv") and os.path.exists("embeddings.npy")):
        raise FileNotFoundError("Run `python prepare_dataset.py` and `python extract_features.py` first.")
    meta = pd.read_csv("metadata.csv")
    feats = {"combined": np.load("embeddings.npy")}
    for k in ["colour", "shape", "design", "clip"]:
        if os.path.exists(f"features/{k}.npy"):
            feats[k] = np.load(f"features/{k}.npy")
    return meta, feats


def spaces():
    return list(load()[1].keys())


@lru_cache(maxsize=16)
def sim(space="combined"):
    X = load()[1][space].astype(np.float64)
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    return X @ X.T


def neighbours(i, k=8, space="combined", other_industry=False):
    """Indices + scores of the k most similar brands to brand i."""
    meta = load()[0]; s = sim(space)[i].copy(); s[i] = -9
    if other_industry:
        s[(meta.industry == meta.industry[i]).values] = -9
    idx = np.argsort(-s)[:k]
    return idx, s[idx]


@lru_cache(maxsize=16)
def project2d(space="combined", method="tsne", seed=0):
    """2-D projection, cached on disk (features/proj_*.npy; deleted whenever extract_features.py re-runs)."""
    cache = f"features/proj_{space}_{method}_{seed}.npy"
    if os.path.exists(cache):
        return np.load(cache)
    P = _project2d(space, method, seed); np.save(cache, P); return P


def _project2d(space, method, seed):
    X = load()[1][space]; n = len(X)
    if method == "pca":
        return PCA(2, random_state=seed).fit_transform(X)
    if method == "umap":
        import umap
        return umap.UMAP(n_neighbors=min(15, n - 1), random_state=seed, metric="cosine").fit_transform(X)
    Z = PCA(min(30, n - 1, X.shape[1]), random_state=seed).fit_transform(X)
    return TSNE(2, perplexity=max(5, min(30, (n - 1) / 3)), init="pca", random_state=seed).fit_transform(Z)


@lru_cache(maxsize=16)
def clusters(space="combined", k=8, seed=0):
    return KMeans(k, n_init=10, random_state=seed).fit_predict(load()[1][space])


def _pair_stats(S, labels):
    lab = np.asarray(labels); same = lab[:, None] == lab[None, :]
    off = ~np.eye(len(lab), dtype=bool)
    return S[same & off].mean(), S[~same].mean()


def cohesion(space, labels, n_perm=2000, seed=0, subset=None):
    """mean cosine within groups vs between groups, + one-sided permutation p-value for (within - between)."""
    S = sim(space); lab = np.asarray(labels)
    if subset is not None:
        S = S[np.ix_(subset, subset)]; lab = lab[subset]
    w, b = _pair_stats(S, lab); rng = np.random.default_rng(seed); obs = w - b
    null = np.array([np.subtract(*_pair_stats(S, rng.permutation(lab))) for _ in range(n_perm)])
    return dict(within=float(w), between=float(b), diff=float(obs), p=float((1 + (null >= obs).sum()) / (n_perm + 1)))


def knn_accuracy(space, labels, k=5, subset=None):
    """Leave-one-out k-NN majority vote accuracy; chance level = majority-class share."""
    S = sim(space).copy(); lab = np.asarray(labels)
    if subset is not None:
        S = S[np.ix_(subset, subset)]; lab = lab[subset]
    np.fill_diagonal(S, -9); hit = 0
    for i in range(len(lab)):
        nn = lab[np.argsort(-S[i])[:k]]
        vals, cnt = np.unique(nn, return_counts=True); hit += vals[cnt.argmax()] == lab[i]
    chance = pd.Series(lab).value_counts(normalize=True).iloc[0]
    return float(hit / len(lab)), float(chance)


def cross_pairs(space, labels, top=10):
    """Most similar pairs whose labels differ (e.g. look-alikes from different industries)."""
    meta = load()[0]; S = np.triu(sim(space), 1); lab = np.asarray(labels); out = []
    for flat in np.argsort(-S, axis=None):
        i, j = divmod(flat, S.shape[1])
        if lab[i] != lab[j]:
            out.append((meta.brand[i], lab[i], meta.brand[j], lab[j], float(S[i, j])))
            if len(out) == top: break
    return out


def summarise(k_clusters=8):
    meta, feats = load(); res = {}
    auto = np.where(meta.industry == "Automotive")[0]
    for sp in feats:
        r = {}
        for name in ["industry", "tier"]:
            lab = meta[name].values
            r[name] = dict(cohesion=cohesion(sp, lab), knn5=knn_accuracy(sp, lab))
            cl = clusters(sp, k_clusters)
            r[name]["cluster_nmi"] = float(normalized_mutual_info_score(lab, cl))
            r[name]["cluster_ari"] = float(adjusted_rand_score(lab, cl))
        r["luxury_vs_mass_within_automotive"] = dict(
            cohesion=cohesion(sp, np.where(meta.tier == "luxury", "luxury", "other"), subset=auto),
            knn5=knn_accuracy(sp, np.where(meta.tier == "luxury", "luxury", "other"), subset=auto))
        r["cross_industry_pairs"] = cross_pairs(sp, meta.industry.values, 10)
        res[sp] = r
    return res


if __name__ == "__main__":
    meta, feats = load(); res = summarise()
    os.makedirs("outputs", exist_ok=True)
    json.dump(res, open("outputs/analysis_summary.json", "w"), indent=1)
    print(f"{len(meta)} brands | spaces: {list(feats)}\nindustry counts: {meta.industry.value_counts().to_dict()}\n")
    print(f"{'space':9s} {'label':9s} {'within':>7s} {'between':>8s} {'diff':>7s} {'perm-p':>7s} {'kNN5':>6s} {'chance':>7s} {'NMI':>6s}")
    for sp, r in res.items():
        for nm in ["industry", "tier"]:
            c = r[nm]["cohesion"]; kn = r[nm]["knn5"]
            print(f"{sp:9s} {nm:9s} {c['within']:7.3f} {c['between']:8.3f} {c['diff']:7.3f} {c['p']:7.4f} {kn[0]:6.2f} {kn[1]:7.2f} {r[nm]['cluster_nmi']:6.2f}")
        c = r["luxury_vs_mass_within_automotive"]["cohesion"]; kn = r["luxury_vs_mass_within_automotive"]["knn5"]
        print(f"{sp:9s} {'lux|auto':9s} {c['within']:7.3f} {c['between']:8.3f} {c['diff']:7.3f} {c['p']:7.4f} {kn[0]:6.2f} {kn[1]:7.2f}")
    print("\nTop cross-industry look-alikes (combined):")
    for a, ia, b, ib, s in res["combined"]["cross_industry_pairs"]:
        print(f"  {s:.3f}  {a} ({ia})  ~  {b} ({ib})")
