"""Rule thresholds, versions, and hyperparameters for the KMCH community-labels
pipeline. Ported verbatim from kmch-ml's KMCH_Community_Labels_Colab.ipynb
(cell 0.2) -- if the source document changes a threshold, change it here and
bump RULE_VERSION/FEATURE_VERSION to match (same "changing a threshold = new
version, never silently reinterpret old results" rule the notebook itself
follows)."""

import datetime as dt

RULE_VERSION = "CL-v1.1"
FEATURE_VERSION = "FV1.1"
RUN_DATE = dt.date.today().isoformat()

REF_YEAR_BE = 2568  # DOPA's latest closed year -- confirmed present in live gold.fact_population_by_area
BASE_SCOPE = "all"  # 'all' (312 units) | 'catchment' -- LQ and tercile base
EXPECTED_UNITS = 312

PROV = {"BKK": "10", "SPK": "11", "CCO": "24"}

TH = dict(
    g1_centre_density=1500, g1_centre_pop=50_000,
    g1_cluster_density=300, g1_cluster_pop=5_000,
    g2_lq=1.25, g2_lq_alt=2.0, g2_workers=500,
    g3_slum_pct=20.0,
    d1_aging=10.0, d1_aged=20.0, d1_super=28.0,
    d2_quantile=2 / 3,
    d3_ratio=1.25, d3_high=1.5,
)

G1_ADJ_TO_CENTRE = True  # units >=300 people/km2 adjacent to an urban_centre -> at least urban_cluster
SLUM_TYPE_KEYWORD = "แออัด"
STRICT_XWALK = True  # a BKK district with any unmatched crosswalk row -> its units' CL-G3 = no_data

DATA_YEAR = {
    # FOREIGN_WORKERS: clinical-dwh now walks DOE's full available report
    # history (~20 months, but only the 2 most recent -- 2569-08/09 -- use
    # a PDF layout this port's extraction recognizes; older reports are
    # skipped, see clinical-dwh/pipeline/extract_load_api_doe_migrant_worker.py's
    # HISTORY note). load_inputs.load_migrant_permits() always reads
    # whichever period is latest live, so this is informational metadata
    # only, not read by any gate/comparison logic -- update it if the live
    # source's latest period moves to a new year.
    "DOPA": 2568, "DIW": 2569, "BMA_COMMUNITY": 2567, "FOREIGN_WORKERS": 2569,
}
SOURCE_ID = {
    "DOPA": "DOPA_POP_2568", "DIW": "DIW_2569_snapshot", "BMA_COMMUNITY": "BMA_COMMUNITY_2567",
    "FOREIGN_WORKERS": "DOE_FW_ALL_2569", "BOUNDARY": "ADM3_POLY_v1.0.0",
}

# ML4 (section 7) -- k-means/Ward + bootstrap stability
SEED = 42
K_RANGE = range(2, 9)  # kept for reference/diagnostics; ML4-R4 fixes k below instead of selecting from this range
ML4_K = 6  # ML4-R4: reverted to k=6 on explicit direction, overriding R3's own k=5 choice.
# R3 picked k=5 over k=6 specifically because it cut bootstrap-unstable units from 41 to 12
# (mean stability 85.1% -> 91.4%, see docs/02_ml4_k_selection.th.html) -- that finding has not
# been re-run or superseded by new analysis, so going back to k=6 is expected to reproduce
# roughly R2's weaker stability (~41 unstable units), not an improvement. Re-run the bootstrap
# stability check after this pipeline run and confirm the resulting numbers are acceptable before
# treating R4's output as production-ready.
# Per this project's own versioning rule ("changing a threshold = new version, never silently
# reinterpret old results"), this bumps the tag from ML4-R3 to ML4-R4 rather than reusing R3
# under a different k.
N_INIT = 50
N_BOOT = 200
BOOT_N_INIT = 20
ARI_MIN = 0.7
JACC_STABLE = 0.75
JACC_DISSOLVE = 0.5
ARI_KM_WARD_MIN = 0.5
UNIT_STAB_MIN = 0.6

# AUCC-R1 (src/clustering_aucc.py + src/priority_aucc.py) -- a second,
# parallel clustering + priority methodology ported from an external
# AUCC-paper patch, run alongside (not replacing) the production ML4 above.
# Named "AUCC-R1", NOT "ML4-R3": that tag is already taken in this project's
# own history (ML4_K's comment above / docs/02_ml4_k_selection.th.html --
# k=5, bootstrap-stability-selected, a different method entirely). Reusing
# it here would silently reinterpret an existing tag, which this project's
# own versioning rule forbids.
ML4_RULE = "AUCC-R1"
ML4_STATUS = "parallel_AUCC_R1"
AUCC_K_RANGE = range(1, 9)  # k=1 is tested too (gap statistic's "no cluster structure" check) -- kept
# separate from K_RANGE above, which belongs to the unrelated production ML4 diagnostics.
GAP_B = 100
GAP_N_INIT = 10
JACC_CLUSTER_MIN = 0.6  # gate on AUCC-R1's own cluster-level Jaccard; distinct from JACC_STABLE/JACC_DISSOLVE above
MIN_CLUSTER_SHARE = 0.05
NAME_Z = 0.5
NAME_MAX = 4
D0_KM = 30.0  # Gaussian access-decay distance (km) for priority.py's gauss_decay()

EPS = 1e-9


def ge(a, b) -> bool:
    """>= comparison with float-rounding tolerance -- a 10.0%-threshold value
    computed as 9.9999999 must still pass, not silently fail the rule."""
    return a is not None and a == a and (a >= b - EPS)  # a == a is a NaN check without importing math/pandas here
