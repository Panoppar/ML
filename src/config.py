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
    "DOPA": 2568, "DIW": 2569, "BMA_COMMUNITY": 2567, "FOREIGN_WORKERS": 2568,
}
SOURCE_ID = {
    "DOPA": "DOPA_POP_2568", "DIW": "DIW_2569_snapshot", "BMA_COMMUNITY": "BMA_COMMUNITY_2567",
    "FOREIGN_WORKERS": "DOE_FW_BKK_2568", "BOUNDARY": "ADM3_POLY_v1.0.0",
}

# ML4 (section 7) -- k-means/Ward + bootstrap stability
SEED = 42
K_RANGE = range(2, 9)
N_INIT = 50
N_BOOT = 200
BOOT_N_INIT = 20
ARI_MIN = 0.7
JACC_STABLE = 0.75
JACC_DISSOLVE = 0.5
ARI_KM_WARD_MIN = 0.5
UNIT_STAB_MIN = 0.6

EPS = 1e-9


def ge(a, b) -> bool:
    """>= comparison with float-rounding tolerance -- a 10.0%-threshold value
    computed as 9.9999999 must still pass, not silently fail the rule."""
    return a is not None and a == a and (a >= b - EPS)  # a == a is a NaN check without importing math/pandas here
