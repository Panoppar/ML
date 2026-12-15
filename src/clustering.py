"""ML4-R4: unsupervised cluster-profile discovery (k-means, bootstrap
stability), 5-feature revision. R2 reconstructed k=6 from a real reference
output (area_profile_cluster_R2.csv, 312 units -- ALL catchment units, not
just is_catchment=1, confirmed by Chachoengsao outer-district unit codes
appearing in it) rather than from literal source, since that "R2" variant
isn't in the originally-captured notebook export. 3 of its 5 features match
the original ML4 (log_density, pct014, pct60); 2 are new, inferred from the
reference's own Thai profile-name vocabulary:
  - "ประชากรเพิ่ม"/"ประชากรหด" (population growing/shrinking) -> a
    multi-year population growth rate, now computable since clinical-dwh's
    DOPA source was extended to a 2560-2568 history (see that project's
    ingest_api_dopa_population.py).
  - "แรงงานโรงงานสูง"/"แรงงานโรงงานต่ำ" (high/low factory labor) ->
    gold.agg_industrial_concentration_by_unit.workers_registered.

R3 switched k from R2's 6 to 5 -- not a feature change, a cluster-count
decision based on comparing k=2/5/6 directly: k=5 cut bootstrap-unstable
units from 41 to 12 (mean stability 85.1% -> 91.4%) while keeping the 3
dense/urban/industrial clusters essentially unchanged from R2 (same names,
sizes within 2 units); only the sparse/rural side lost a sub-split (3
flavors -> 2). See docs/02_ml4_k_selection.th.html for the full writeup
that decision was based on, and notebooks/ml4_k_comparison_maps.ipynb for
the maps comparing k=2/5/6 directly.

R4 reverts k to 6 on explicit direction, overriding R3's own choice above --
this was NOT re-derived from a new stability comparison, so expect roughly
R2's weaker bootstrap stability (~41 unstable units) to reappear rather than
R3's ~12. Re-check the bootstrap stability output after running this and
confirm it's acceptable before treating R4 as production-ready; if not,
either revert to R3 (k=5) or investigate why k=6 is unstable before shipping.

k is fixed at config.ML4_K, not auto-selected via silhouette/ARI like the
original ML4 -- the Ward/ARI consistency check is kept as a diagnostic
only, not a selection gate.

Profile naming reverse-engineered from R2 reference's own label pattern
(1-4 descriptors per cluster, e.g. C5 = "หนาแน่น" alone vs C1 = 4 joined
descriptors): for each cluster centroid, a feature is named only if its
|z-score| clears a salience threshold, ordered most-salient-first -- not
confirmed against literal source, so exact wording for a given cluster may
differ from the reference on a re-run with different live data."""

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

import config

FEATURE_COLS = ["log_density", "pct014", "pct60", "pop_growth", "log_factory_workers"]

# (feature, low_label, high_label) -- label chosen by the centroid's z-score
# sign; a feature is only included in a cluster's name if |z| >= SALIENCE_Z.
# Phrases (not bare adjectives) so the joined name reads as "a dense urban
# zone and an aging society", not a dash-joined keyword chain -- reuses the
# same Thai vocabulary already used for the CL-G/CL-D rule labels
# (เขตอุตสาหกรรม, สังคมสูงวัย) where the concept overlaps, so the two
# labeling systems (rule-based CL-G/CL-D vs this ML4 clustering) read
# consistently rather than using different words for the same idea.
_FEATURE_LABELS = {
    "log_density": ("เขตชนบท", "เขตเมืองหนาแน่น"),
    "pct014": ("สัดส่วนเด็กต่ำ", "สัดส่วนเด็กสูง"),
    "pct60": ("สังคมวัยหนุ่มสาว", "สังคมสูงวัย"),
    "pop_growth": ("ประชากรถดถอย", "ประชากรขยายตัว"),
    "log_factory_workers": ("นอกเขตอุตสาหกรรม", "เขตอุตสาหกรรม"),
}
SALIENCE_Z = 0.4


def _growth_rate(pop_history: pd.DataFrame) -> pd.Series:
    """-> Series indexed by area_key: CAGR between each unit's earliest and
    latest available population-history year (not a fixed global year pair
    -- some (unit, year) combinations are missing, see clinical-dwh's own
    ingest_api_dopa_population.py for the known gaps). NaN where a unit has
    only one year of history or non-positive population in the base year."""
    rows = []
    for area_key, grp in pop_history.dropna(subset=["pop_total"]).groupby("area_key"):
        grp = grp.sort_values("year_be")
        if len(grp) < 2:
            rows.append((area_key, np.nan))
            continue
        first, last = grp.iloc[0], grp.iloc[-1]
        years_span = last["year_be"] - first["year_be"]
        if years_span <= 0 or first["pop_total"] <= 0:
            rows.append((area_key, np.nan))
            continue
        cagr = (last["pop_total"] / first["pop_total"]) ** (1 / years_span) - 1
        rows.append((area_key, cagr))
    return pd.Series(dict(rows), name="pop_growth")


def _build_features(dim_area: pd.DataFrame, pop_frame: pd.DataFrame, pop_history: pd.DataFrame,
                     lq_summary: pd.DataFrame) -> pd.DataFrame:
    """-> one row per catchment unit (ALL 312, not catchment-scoped -- see
    module docstring) with the 5 FEATURE_COLS."""
    area = dim_area.set_index("area_key")
    feats = pop_frame.set_index("area_key").copy()
    feats = feats.join(area[["unit_code"]], how="inner")
    feats = feats[feats["pop_denom"] > 0]
    feats["log_density"] = np.log1p(feats["density"].clip(lower=0))

    feats = feats.join(_growth_rate(pop_history), how="left")

    workers = lq_summary.set_index("area_key")["workers_registered"]
    feats = feats.join(workers.rename("workers_registered"), how="left")
    feats["log_factory_workers"] = np.log1p(feats["workers_registered"].fillna(0).clip(lower=0))

    return feats[["unit_code"] + FEATURE_COLS].dropna()


def _zscore(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    z = df.copy()
    for c in cols:
        mu, sd = df[c].mean(), df[c].std(ddof=0)
        z[c] = (df[c] - mu) / sd if sd > 0 else 0.0
    return z


def _profile_name(centroid_z: dict) -> str:
    salient = sorted(
        ((feat, z) for feat, z in centroid_z.items() if abs(z) >= SALIENCE_Z),
        key=lambda item: abs(item[1]), reverse=True,
    )
    if not salient:
        # Nothing stands out for this cluster -- fall back to the single
        # most-distinctive feature anyway, rather than an empty name.
        feat, z = max(centroid_z.items(), key=lambda item: abs(item[1]))
        salient = [(feat, z)]
    labels = [_FEATURE_LABELS[feat][1 if z > 0 else 0] for feat, z in salient]
    # Natural Thai list phrasing ("A B และ C") from full descriptive phrases,
    # not a raw en-dash-joined keyword tag chain -- purely cosmetic (same
    # salience selection, same cluster assignment), so this does NOT bump
    # FEATURE_VERSION: nothing about which cluster a unit belongs to, or how
    # stability is computed, changes -- only how the name reads.
    if len(labels) == 1:
        return labels[0]
    return " ".join(labels[:-1]) + f" และ{labels[-1]}"


def run_ml4(dim_area: pd.DataFrame, pop_frame: pd.DataFrame, pop_history: pd.DataFrame,
            lq_summary: pd.DataFrame) -> pd.DataFrame | None:
    """-> DataFrame (unit_code, cluster_id, profile_name, dist_to_centroid,
    second_nearest_gap, stability, unstable, k, algorithm, seed,
    feature_version, ml4_rule, status, run_date), or None if too few units
    have complete features for k=config.K clusters."""
    raw = _build_features(dim_area, pop_frame, pop_history, lq_summary)
    if len(raw) < config.ML4_K + 1:
        return None

    z = _zscore(raw, FEATURE_COLS)
    X = z[FEATURE_COLS].to_numpy()

    k = config.ML4_K
    km = KMeans(n_clusters=k, n_init=config.N_INIT, random_state=config.SEED).fit(X)
    # Ward/ARI agreement kept as a diagnostic only -- k is fixed, not
    # selected by this check (see module docstring).
    ward = AgglomerativeClustering(n_clusters=k, linkage="ward").fit(X)
    ari = adjusted_rand_score(km.labels_, ward.labels_)
    silhouette = silhouette_score(X, km.labels_)
    print(f"[ml4] k={k} fixed | kmeans-vs-ward ARI={ari:.3f} | silhouette={silhouette:.3f}")

    labels = km.labels_
    centroids = km.cluster_centers_

    # bootstrap stability: resample with replacement, refit, Hungarian-align
    # bootstrap cluster indices to the original centroids, then track how
    # often each unit's aligned bootstrap label matches its original label.
    rng = np.random.default_rng(config.SEED)
    n = len(raw)
    match_count = np.zeros(n)
    seen_count = np.zeros(n)
    for _ in range(config.N_BOOT):
        idx = rng.integers(0, n, size=n)
        boot_km = KMeans(n_clusters=k, n_init=config.BOOT_N_INIT, random_state=int(rng.integers(0, 2**31))).fit(X[idx])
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
        c: _profile_name({FEATURE_COLS[j]: centroids[c, j] for j in range(len(FEATURE_COLS))})
        for c in range(k)
    }

    out = raw[["unit_code"]].copy()
    out["cluster_id"] = [f"C{c + 1}" for c in labels]
    out["profile_name"] = [cluster_profile_names[c] for c in labels]
    out["dist_to_centroid"] = np.round(dist_to_centroid, 4)
    out["second_nearest_gap"] = np.round(second_nearest_gap, 4)
    out["stability"] = np.round(stability, 4)
    out["unstable"] = stability < config.UNIT_STAB_MIN
    out["k"] = k
    out["algorithm"] = "kmeans"
    out["seed"] = config.SEED
    out["feature_version"] = config.FEATURE_VERSION
    out["ml4_rule"] = "ML4-R4"
    out["status"] = "production_R4"
    out["run_date"] = config.RUN_DATE
    return out
