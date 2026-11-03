"""ML4: unsupervised cluster-profile discovery (k-means + Ward comparison +
bootstrap stability), reconstructed from kmch-ml's notebook section 7.
Hyperparameters (SEED/K_RANGE/N_INIT/N_BOOT/etc) are captured verbatim from
the notebook's own config cell; the exact feature set (log_density, pct_0_14,
pct_60_plus) is inferred from clinical-dwh's own gap-closure doc, which names
these specific two gaps (population age-bands, dim_area.area_km2) as what
this clustering step's own "variables" list depends on -- and from a real
reference output row's Thai profile_name ("เด็กน้อย–หนาแน่น–สูงวัย" = "few
children-dense-aging"), which encodes exactly those 3 dimensions. The
bootstrap-stability algorithm itself (per-unit stability via Hungarian-
aligned resampled cluster labels) was NOT captured verbatim from the
notebook and is a reasonable reconstruction from the hyperparameter names
and scipy imports (linear_sum_assignment) the notebook's own setup cell
shows -- validate against
kmch_community_labels_CL-v1.1_2026-10-30/out/area_profile_cluster.csv
before trusting this module's exact numbers."""

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

import config


def _build_features(dim_area: pd.DataFrame, pop_frame: pd.DataFrame) -> pd.DataFrame:
    """-> one row per catchment unit with log_density, pct014, pct60 --
    base=catchment (is_catchment=1) only, matching BASE_SCOPE='catchment'
    being the natural scope for a catchment-targeting cluster profile even
    though the rule-based labels above use BASE_SCOPE='all'."""
    area = dim_area.set_index("area_key")
    feats = pop_frame.set_index("area_key").copy()
    feats = feats.join(area[["unit_code", "is_catchment", "area_km2"]], how="inner")
    feats = feats[feats["is_catchment"]]
    feats = feats[feats["pop_denom"] > 0]
    feats["log_density"] = np.log1p(feats["density"].clip(lower=0))
    return feats[["unit_code", "log_density", "pct014", "pct60"]].dropna()


def _zscore(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    z = df.copy()
    for c in cols:
        mu, sd = df[c].mean(), df[c].std(ddof=0)
        z[c] = (df[c] - mu) / sd if sd > 0 else 0.0
    return z


def _profile_name(centroid: dict) -> str:
    parts = []
    parts.append("หนาแน่น" if centroid["log_density"] > 0 else "โปร่ง")
    parts.append("เด็กน้อย" if centroid["pct014"] < 0 else "เด็กมาก")
    parts.append("สูงวัย" if centroid["pct60"] > 0 else "วัยทำงาน")
    return "–".join(parts)


def run_ml4(dim_area: pd.DataFrame, pop_frame: pd.DataFrame) -> pd.DataFrame | None:
    """-> DataFrame (unit_code, cluster_id, profile_name, dist_to_centroid,
    second_nearest_gap, stability, unstable, k, algorithm, seed,
    feature_version, run_date), or None if no stable k was found (matches
    the source notebook's own PROFILE=None / "skip this output" behaviour --
    writeback.py must only write area_profile_cluster rows when this isn't None)."""
    feat_cols = ["log_density", "pct014", "pct60"]
    raw = _build_features(dim_area, pop_frame)
    if len(raw) < max(config.K_RANGE) + 1:
        return None

    z = _zscore(raw, feat_cols)
    X = z[feat_cols].to_numpy()

    best_k, best_score, best_km = None, -1.0, None
    for k in config.K_RANGE:
        km = KMeans(n_clusters=k, n_init=config.N_INIT, random_state=config.SEED).fit(X)
        ward = AgglomerativeClustering(n_clusters=k, linkage="ward").fit(X)
        ari = adjusted_rand_score(km.labels_, ward.labels_)
        if ari < config.ARI_KM_WARD_MIN:
            continue
        score = silhouette_score(X, km.labels_)
        if score > best_score:
            best_k, best_score, best_km = k, score, km

    if best_km is None:
        return None

    labels = best_km.labels_
    centroids = best_km.cluster_centers_

    # bootstrap stability: resample with replacement, refit, Hungarian-align
    # bootstrap cluster indices to the original centroids, then track how
    # often each unit's aligned bootstrap label matches its original label.
    rng = np.random.default_rng(config.SEED)
    n = len(raw)
    match_count = np.zeros(n)
    seen_count = np.zeros(n)
    for _ in range(config.N_BOOT):
        idx = rng.integers(0, n, size=n)
        boot_km = KMeans(n_clusters=best_k, n_init=config.BOOT_N_INIT, random_state=int(rng.integers(0, 2**31))).fit(X[idx])
        cost = np.linalg.norm(boot_km.cluster_centers_[:, None, :] - centroids[None, :, :], axis=2)
        row_ind, col_ind = linear_sum_assignment(cost)
        align = dict(zip(row_ind, col_ind))
        boot_labels_aligned = np.array([align.get(lbl, lbl) for lbl in boot_km.labels_])
        for pos, orig_i in enumerate(idx):
            seen_count[orig_i] += 1
            if boot_labels_aligned[pos] == labels[orig_i]:
                match_count[orig_i] += 1

    with np.errstate(invalid="ignore", divide="ignore"):
        stability = np.where(seen_count > 0, match_count / seen_count, np.nan)

    dist_to_centroid = np.linalg.norm(X - centroids[labels], axis=1)
    all_dists = np.linalg.norm(X[:, None, :] - centroids[None, :, :], axis=2)
    sorted_dists = np.sort(all_dists, axis=1)
    second_nearest_gap = sorted_dists[:, 1] - sorted_dists[:, 0]

    cluster_profile_names = {
        c: _profile_name({feat_cols[j]: centroids[c, j] for j in range(len(feat_cols))})
        for c in range(best_k)
    }

    out = raw[["unit_code"]].copy()
    out["cluster_id"] = [f"C{c + 1}" for c in labels]
    out["profile_name"] = [cluster_profile_names[c] for c in labels]
    out["dist_to_centroid"] = np.round(dist_to_centroid, 4)
    out["second_nearest_gap"] = np.round(second_nearest_gap, 4)
    out["stability"] = np.round(stability, 4)
    out["unstable"] = stability < config.UNIT_STAB_MIN
    out["k"] = best_k
    out["algorithm"] = "kmeans"
    out["seed"] = config.SEED
    out["feature_version"] = config.FEATURE_VERSION
    out["run_date"] = config.RUN_DATE
    return out
