"""AUCC-R1: area-profile clustering used in the AUCC paper (k-means + gap
statistic + bootstrap stability). Ported, with minimal changes, from an
external patch bundle (originally labeled "ML4-R3" by its own files -- that
tag collides with this project's own already-documented ML4-R3, a
different k=5/bootstrap-stability method, see docs/02_ml4_k_selection.th.html; this
version is renamed AUCC-R1 so the two never collide under the same tag).

Since 2027-01-02 this is the project's only clustering: it writes
gold.ml_area_profile_cluster and feeds priority_aucc.py. It replaced ML4-R4
(k-means with k fixed at 6, no auto-selection), whose rows stay in that
table under ml4_rule='ML4-R4'.

Validated 2026-12-20 against live warehouse data: gap statistic table,
selected k, and cluster sizes reproduced the patch's own
expected_k_selection.csv exactly (see scratch_validate_aucc_r1.py).

Changes from ML4-R4, the method it replaced:
  * K_RANGE = 1-8 (config.AUCC_K_RANGE). k = 1 means "no cluster structure"
    and is tested with the gap statistic (Tibshirani, Walther & Hastie
    2001), B = GAP_B reference sets drawn uniformly in the PCA-aligned box.
  * If Gap(1) >= Gap(2) - s_2 -> no structure, no profile is written.
  * Gates for k >= 2 + one more: no cluster may be driven by a single
    feature (|z| >= 2 on one feature, all others < 0.5).
  * Selection: smallest gated k that passes the 1-SE rule
    Gap(k) >= Gap(k+1) - s_{k+1}.
  * Cluster codes/names: for k = 6 each cluster is matched (Hungarian on
    cosine similarity of centroid z-scores) to the six named groups used in
    the paper (C1-C6 below), so cluster_id / profile_name equal the paper's
    codes. For any other k, clusters are auto-named and numbered by pct60
    (highest = C1).
After run_ml4, LAST_FEATURES (unit features + cluster) and LAST_SELECTION
(metrics per k) are kept on this module for priority_aucc.py and checking."""

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

import config

FEATURE_COLS = ["pct60", "pct014", "log_density", "workers_per_1000_log1p", "pop_change_5y"]

_WORD = {
    "pct60": ("สูงวัย", "สูงวัยน้อย"),
    "pct014": ("เด็กมาก", "เด็กน้อย"),
    "log_density": ("หนาแน่น", "เบาบาง"),
    "workers_per_1000_log1p": ("แรงงานโรงงานสูง", "แรงงานโรงงานต่ำ"),
    "pop_change_5y": ("ประชากรเพิ่ม", "ประชากรหด"),
}

# Paper groups (k = 6): code, name, prototype sign pattern on
# (pct60, pct014, log_density, workers_per_1000_log1p, pop_change_5y).
PAPER_GROUPS = [
    ("C1", "ย่านเมืองเก่า ผู้สูงอายุมาก", (1, -1, 1, -.5, -1)),
    ("C5", "เมืองหนาแน่นทั่วไป วัยทำงาน", (0, -.5, .7, 0, -.3)),
    ("C2", "ชนบทและชานเมืองที่มีโรงงานมาก", (0, .4, -1, 1, 0)),
    ("C4", "เมืองอุตสาหกรรมเติบโต ครอบครัวหนุ่มสาว", (-1, 1, 0, 1.2, 1.5)),
    ("C3", "ชานเมืองครอบครัวเด็ก", (-.7, 1, -1, -1, .5)),
    ("C6", "ชนบทผู้สูงอายุ ไม่มีโรงงาน", (.7, 0, -1, -1.5, -.2)),
]

LAST_FEATURES = None
LAST_SELECTION = None


def _cfg(name, default):
    return getattr(config, name, default)


def _build_features(dim_area, pop_frame, pop_history, lq_summary):
    """One row per unit (all 312) with FEATURE_COLS."""
    area = dim_area[["area_key", "unit_code", "province_code"]].copy()
    pf = pop_frame[["area_key", "pct60", "pct014", "density", "pop_denom"]]
    f = area.merge(pf, on="area_key", how="left")

    hist = pop_history.dropna(subset=["pop_total"])
    y_ref, y_base = config.REF_YEAR_BE, config.REF_YEAR_BE - 5
    pop_ref = hist[hist["year_be"] == y_ref].groupby("area_key")["pop_total"].sum()
    pop_base = hist[hist["year_be"] == y_base].groupby("area_key")["pop_total"].sum()
    f["pop_ref"] = f["area_key"].map(pop_ref)
    f["pop_5y_ago"] = f["area_key"].map(pop_base)

    workers = lq_summary.set_index("area_key")["workers_registered"]
    f["workers"] = pd.to_numeric(f["area_key"].map(workers), errors="coerce").fillna(0)

    with np.errstate(divide="ignore", invalid="ignore"):
        f["log_density"] = np.log(f["density"])
        f["workers_per_1000_log1p"] = np.log1p(f["workers"] / f["pop_denom"] * 1000)
        f["pop_change_5y"] = (f["pop_ref"] - f["pop_5y_ago"]) / f["pop_5y_ago"]
    f = f.replace([np.inf, -np.inf], np.nan)
    missing_base = int(f["pop_5y_ago"].isna().sum())
    if missing_base:
        print(f"[ml4-aucc] {missing_base} units have no DOPA pop for {y_base} -> pop_change_5y missing")
    return f.sort_values("unit_code").reset_index(drop=True)


def _select_features(f):
    feats = list(FEATURE_COLS)
    miss = f[feats].isna().mean()
    dropped = miss[miss > 0.2].index.tolist()
    if dropped:
        print(f"[ml4-aucc] dropping features missing > 20%: {dropped}")
    feats = [c for c in feats if c not in dropped]
    mask = f[feats].notna().all(axis=1)
    corr = f.loc[mask, feats].corr()
    drop_corr = []
    for i, a in enumerate(feats):
        for b in feats[i + 1:]:
            if abs(corr.loc[a, b]) > 0.8 and a not in drop_corr and b not in drop_corr:
                drop_corr.append(b)
                print(f"[ml4-aucc] |r({a},{b})| = {abs(corr.loc[a, b]):.2f} > 0.8 -> dropping {b}")
    feats = [c for c in feats if c not in drop_corr]
    mask = f[feats].notna().all(axis=1)
    return feats, mask


def _bootstrap(X, k, base_labels):
    """-> (mean ARI, 5th pct ARI, per-cluster Jaccard, per-unit stability)."""
    rng = np.random.default_rng(config.SEED)
    n = len(X)
    aris, jac = [], np.zeros((config.N_BOOT, k))
    same, cnt = np.zeros(n), np.zeros(n)
    for b in range(config.N_BOOT):
        idx = rng.integers(0, n, n)
        uq = np.unique(idx)
        km = KMeans(n_clusters=k, n_init=config.BOOT_N_INIT, random_state=config.SEED + b + 1).fit(X[idx])
        lab = km.predict(X)
        aris.append(adjusted_rand_score(base_labels[uq], lab[uq]))
        for c in range(k):
            A = set(uq[base_labels[uq] == c])
            jac[b, c] = max(
                (len(A & set(uq[lab[uq] == c2])) / len(A | set(uq[lab[uq] == c2]))) if A else 0
                for c2 in range(k)
            )
        ct = pd.crosstab(base_labels, lab).reindex(index=range(k), columns=range(k), fill_value=0).values
        r, c_ = linear_sum_assignment(-ct)
        mp = dict(zip(c_, r))
        mapped = np.array([mp.get(l, -1) for l in lab])
        same += mapped == base_labels
        cnt += 1
    return float(np.mean(aris)), float(np.percentile(aris, 5)), jac.mean(0), same / cnt


def _gap_statistic(X, ks):
    """Tibshirani et al. 2001; reference = uniform in the PCA-aligned box. Natural log."""
    rng = np.random.default_rng(config.SEED)
    B, n_init = _cfg("GAP_B", 100), _cfg("GAP_N_INIT", 10)
    Xc = X - X.mean(0)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    Xp = Xc @ Vt.T
    refs = [rng.uniform(Xp.min(0), Xp.max(0), size=Xp.shape) @ Vt for _ in range(B)]
    out = {}
    for k in ks:
        W = KMeans(n_clusters=k, n_init=n_init, random_state=config.SEED).fit(X).inertia_
        lw = np.log([KMeans(n_clusters=k, n_init=n_init, random_state=config.SEED + b + 1).fit(R).inertia_
                     for b, R in enumerate(refs)])
        out[k] = dict(gap=lw.mean() - np.log(W), s=lw.std() * np.sqrt(1 + 1 / B))
    return out


def _order_by_pct60(X, feats, lab):
    z = pd.DataFrame(X, columns=feats).assign(c=lab).groupby("c")["pct60"].mean().sort_values(ascending=False)
    m = {old: new for new, old in enumerate(z.index)}
    return np.array([m[l] for l in lab]), m


def _single_var_clusters(Z):
    return [c for c, r in Z.iterrows()
            if (r.abs() >= 2).sum() == 1 and (r.abs().drop(r.abs().idxmax()) < .5).all()]


def _auto_names(Z):
    names = {}
    for c, r in Z.iterrows():
        top = r[r.abs() >= config.NAME_Z].abs().sort_values(ascending=False).index[:config.NAME_MAX]
        names[c] = "–".join(_WORD[f][0] if r[f] > 0 else _WORD[f][1] for f in top) or "ใกล้ค่าเฉลี่ย"
    return names


def _paper_codes(Z):
    """k = 6 -> {cluster: (code, name)} matched to PAPER_GROUPS."""
    cols = ["pct60", "pct014", "log_density", "workers_per_1000_log1p", "pop_change_5y"]
    if len(Z) != len(PAPER_GROUPS) or not set(cols) <= set(Z.columns):
        return None
    zp = Z[cols].values
    pn = np.array([g[2] for g in PAPER_GROUPS], float)
    cos = (zp / np.linalg.norm(zp, axis=1, keepdims=True)) @ (pn / np.linalg.norm(pn, axis=1, keepdims=True)).T
    r_, c_ = linear_sum_assignment(-cos)
    res = {}
    for r, c in zip(r_, c_):
        res[Z.index[r]] = PAPER_GROUPS[c][:2]
        print(f"[ml4-aucc] cluster -> {PAPER_GROUPS[c][0]} {PAPER_GROUPS[c][1]} (cosine {cos[r, c]:.2f})")
    if cos[r_, c_].min() < 0.5:
        print("[ml4-aucc] WARNING: a cluster matches its paper group weakly (cosine < 0.5) -- check names")
    return res


def run_ml4(dim_area, pop_frame, pop_history, lq_summary):
    """-> DataFrame (unit_code, cluster_id, profile_name, dist_to_centroid,
    second_nearest_gap, stability, unstable, k, algorithm, seed,
    feature_version, ml4_rule, status, run_date) -- or None when the data
    have no cluster structure / no k passes the gates."""
    global LAST_FEATURES, LAST_SELECTION
    f = _build_features(dim_area, pop_frame, pop_history, lq_summary)
    feats, mask = _select_features(f)
    print(f"[ml4-aucc] features: {feats} | fit units {int(mask.sum())}/{len(f)} | no_data {int((~mask).sum())}")

    X = f.loc[mask, feats].to_numpy(dtype=float)
    X = (X - X.mean(0)) / X.std(0)
    n = len(X)
    ks = [k for k in config.AUCC_K_RANGE if k < n]
    gap = _gap_statistic(X, ks + [max(ks) + 1])
    print("[ml4-aucc] gap statistic done")

    rows, fits = [], {}
    for k in ks:
        km = KMeans(n_clusters=k, n_init=config.N_INIT, random_state=config.SEED).fit(X)
        row = dict(k=k, gap=gap[k]["gap"], gap_s=gap[k]["s"], gap_next_minus_s=gap[k + 1]["gap"] - gap[k + 1]["s"])
        row["gap_1se_ok"] = bool(row["gap"] >= row["gap_next_minus_s"])
        if k == 1:
            fits[k] = dict(model=km, labels=km.labels_, jac=np.array([1.0]), stab=np.ones(n))
            row.update(min_share=1.0)
        else:
            ari, ari5, jac_raw, stab = _bootstrap(X, k, km.labels_)
            lab, m = _order_by_pct60(X, feats, km.labels_)
            jac = np.zeros(k)
            for old, new in m.items():
                jac[new] = jac_raw[old]
            km.cluster_centers_ = km.cluster_centers_[[old for old, _ in sorted(m.items(), key=lambda t: t[1])]]
            ward = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)
            Zk = pd.DataFrame(X, columns=feats).assign(c=lab).groupby("c").mean()
            fits[k] = dict(model=km, labels=lab, jac=jac, stab=stab)
            row.update(silhouette=silhouette_score(X, lab), ari_boot=ari, ari_boot_p5=ari5,
                       jaccard_min=float(jac.min()), ari_km_vs_ward=adjusted_rand_score(lab, ward),
                       min_share=np.bincount(lab).min() / n, single_var=len(_single_var_clusters(Zk)))
        rows.append(row)
        print(f"[ml4-aucc] k={k} done")
    sel = pd.DataFrame(rows)
    sel["pass"] = ((sel.k >= 2) & (sel.ari_boot >= config.ARI_MIN) & (sel.jaccard_min >= config.JACC_CLUSTER_MIN)
                   & (sel.ari_km_vs_ward >= config.ARI_KM_WARD_MIN) & (sel.min_share >= config.MIN_CLUSTER_SHARE)
                   & (sel.single_var.fillna(0) == 0))
    LAST_SELECTION = sel
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(sel.round(3).to_string(index=False))

    g = sel.set_index("k")
    if 1 in g.index and g.loc[1, "gap"] >= g.loc[1, "gap_next_minus_s"]:
        print(f"[ml4-aucc] {config.ML4_RULE}: Gap(1) >= Gap(2) - s2 -> no cluster structure, profile not written")
        return None
    cand = sel[sel["pass"]]
    one_se = cand[cand.gap_1se_ok]
    if len(one_se):
        k = int(one_se.k.min()); why = "smallest gated k passing the 1-SE rule"
    elif len(cand):
        k = int(cand.sort_values("gap", ascending=False).k.iloc[0]); why = "no gated k passes 1-SE -> highest Gap"
    else:
        print(f"[ml4-aucc] {config.ML4_RULE}: no k passes the stability gates -- profile not written")
        return None
    print(f"[ml4-aucc] {config.ML4_RULE}: selected k={k} ({why})")

    fit = fits[k]
    lab = fit["labels"]
    Z = pd.DataFrame(X, columns=feats).assign(c=lab).groupby("c").mean()
    paper = _paper_codes(Z) if k == len(PAPER_GROUPS) else None
    if paper:
        codes = {c: paper[c][0] for c in Z.index}
        names = {c: paper[c][1] for c in Z.index}
    else:
        codes = {c: f"C{c + 1}" for c in Z.index}
        names = _auto_names(Z)
    d = np.linalg.norm(X[:, None, :] - fit["model"].cluster_centers_[None], axis=2)
    srt = np.sort(d, axis=1)

    fitted = pd.DataFrame({
        "unit_code": f.loc[mask, "unit_code"].values,
        "cluster_id": [codes[c] for c in lab],
        "profile_name": [names[c] for c in lab],
        "dist_to_centroid": srt[:, 0].round(4),
        "second_nearest_gap": (srt[:, 1] - srt[:, 0]).round(4),
        "stability": fit["stab"].round(4),
    })
    fitted["unstable"] = fitted["stability"] < config.UNIT_STAB_MIN
    nd = pd.DataFrame({"unit_code": f.loc[~mask, "unit_code"].values, "cluster_id": "no_data",
                       "profile_name": "no_data", "dist_to_centroid": np.nan, "second_nearest_gap": np.nan,
                       "stability": np.nan, "unstable": False})
    out = pd.concat([fitted, nd], ignore_index=True)
    out["k"] = k
    out["algorithm"] = "kmeans"
    out["seed"] = config.SEED
    out["feature_version"] = config.FEATURE_VERSION
    out["ml4_rule"] = config.ML4_RULE
    out["status"] = config.ML4_STATUS
    out["run_date"] = config.RUN_DATE

    feat = f.copy()
    feat["cluster_id"] = feat["unit_code"].map(out.set_index("unit_code")["cluster_id"])
    feat["stability"] = feat["unit_code"].map(out.set_index("unit_code")["stability"])
    zfull = pd.DataFrame(np.nan, index=f.index, columns=feats)
    zfull.loc[mask] = X
    feat = feat.join(zfull.add_prefix("z_"))
    LAST_FEATURES = feat

    for c in Z.index:
        print(f"[ml4-aucc] {codes[c]} n={int((lab == c).sum())} jaccard={fit['jac'][c]:.3f} "
              f"unstable={int(((lab == c) & (fit['stab'] < config.UNIT_STAB_MIN)).sum())} {names[c]}")
    return out
