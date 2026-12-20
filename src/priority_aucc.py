"""Priority score, market potential, and recommended actions for AUCC-R1
(AUCC paper section 3.5). REPLACES, for the AUCC-R1 path only, the old
Metabase need_score (2*max(growth,0) + travel_min + burden/100 + 20 if
unstable), which had no documented formula source -- this one does:

  a(d)   = [exp(-1/2 (d/d0)^2) - exp(-1/2)] / [1 - exp(-1/2)]  if d <= d0, else 0
           d = straight-line km unit centroid -> hospital (dim_area.dist_to_kmch_km), d0 = D0_KM (30)
  MP_p   = N_p * a(d)      N_p: 60+ people (elderly), 0-14 people (child/family),
                           registered factory workers (employee check-up), all people (general)
  PS     = 50 * [norm(ln(1 + MP_general)) + norm(g)]   g = 5-year population change
           norm = min-max over units in the service area (catchment tier core/primary/extended);
           PS is NULL outside the service area.

Must be called after clustering_aucc.run_ml4() in the SAME process -- reads
clustering_aucc.LAST_FEATURES, which is never persisted to any gold table.
Ported from an external AUCC-paper patch; only the `import clustering` line
was changed, to point at this project's clustering_aucc.py instead of a
standalone clustering.py of its own.

Validated 2026-12-20 against live warehouse data (see
scratch_validate_aucc_r1.py): top-4 priority units matched the patch's own
reference output exactly."""

import numpy as np
import pandas as pd

import config
import clustering_aucc as clustering

D0_KM = getattr(config, "D0_KM", 30.0)
SERVICE_TIERS = ("core", "primary", "extended")

# package to sell now, per paper group (paper Table 6, first column)
PACKAGE = {
    "C4": "ตรวจสุขภาพประจำปีพนักงาน, ตรวจก่อนเข้าทำงาน, ตรวจสุขภาพอายุ 20–39 ปี",
    "C5": "ตรวจสุขภาพอายุ 40 ปีขึ้นไป, คัดกรองโรคเรื้อรังเชิงรุก, คัดกรองมะเร็งสตรี",
    "C3": "ตรวจสุขภาพอายุ 20–39 ปี, วัคซีนไข้หวัดใหญ่ทั้งครอบครัว",
    "C2": "ตรวจสุขภาพประจำปีพนักงาน, ตรวจตามความเสี่ยงหมวดอิเล็กทรอนิกส์และอาหาร",
    "C1": "ตรวจสุขภาพอายุ 50 ปีขึ้นไป, คัดกรองโรคเรื้อรังเชิงรุก, วัคซีนไข้หวัดใหญ่",
    "C6": "คัดกรองโรคเรื้อรังเชิงรุก, วัคซีนไข้หวัดใหญ่",
}
DRIVER = {"pct60": "สัดส่วนผู้สูงอายุ", "pct014": "สัดส่วนเด็ก", "log_density": "ความหนาแน่น",
          "workers_per_1000_log1p": "แรงงานโรงงาน", "pop_change_5y": "อัตราเติบโตประชากร"}


def gauss_decay(d, d0=D0_KM):
    d = np.asarray(d, dtype=float)
    e = np.exp(-0.5)
    w = (np.exp(-0.5 * (d / d0) ** 2) - e) / (1 - e)
    return np.where(d <= d0, w, 0.0)


def _minmax(s):
    s = s.astype(float)
    r = s.max() - s.min()
    return (s - s.min()) / r if r > 0 else s * 0


def _labels_wide(labels):
    """labels: the community-label rows labels.py writes (long: one row per
    unit x rule). Finds the rule-id column (values like 'CL-G2') and the value
    column, -> wide frame unit_code, CL-G1 ... CL-D3."""
    if labels is None or len(labels) == 0:
        return pd.DataFrame(columns=["unit_code"])
    if "CL-G2" in labels.columns:                                   # already wide
        return labels
    rule_col = next(c for c in labels.columns
                    if labels[c].astype(str).str.match(r"^CL-[GD]\d$").mean() > 0.5)
    val_col = next((c for c in ["label_value", "value", "label", "class", "label_class"] if c in labels.columns), None)
    if val_col is None:
        raise KeyError(f"label value column not found in {list(labels.columns)} -- set it in priority._labels_wide")
    return labels.pivot_table(index="unit_code", columns=rule_col, values=val_col, aggfunc="first").reset_index()


def _action(r):
    if r.unstable:
        return "ตรวจสอบก่อน (กลุ่มไม่เสถียร)"
    if not r.in_service:
        return "ร่วมกับหน่วยงานในพื้นที่/บริการทางไกล" if r.cluster_id in ("C1", "C6") else "ติดตามตามรอบปกติ"
    if r.cluster_id == "C4":
        return "ส่งเสริมการตลาดแพ็กเกจครอบครัวพร้อมตรวจสุขภาพพนักงาน"
    if r.cluster_id == "C6":
        return "คัดกรองผู้สูงอายุร่วมกับหน่วยงานในพื้นที่"
    if r.get("CL-G2") == "industrial" or r.cluster_id == "C2":
        return "เสนอข้อตกลงตรวจสุขภาพพนักงานกับสถานประกอบการ"
    if r.get("CL-D1") in ("aged", "super_aged") and r.cluster_id == "C1":
        return "จัดบริการผู้สูงอายุเชิงรุก"
    if r.get("CL-D2") == "high_child":
        return "ส่งเสริมการตลาดแพ็กเกจเด็กและครอบครัว"
    return "ส่งเสริมการตลาดตรวจสุขภาพประจำปี"


def run_priority(dim_area, profile, labels=None):
    """dim_area: needs unit_code, dist_to_kmch_km, catchment_tier.
    profile: output of clustering_aucc.run_ml4 (run it first in the same process).
    labels: community-label rows (long or wide) for the action rules.
    -> one row per unit: unit_code, cluster_id, profile_name, dist_km, in_service,
       access_w, pop_total, pop_60p, pop_0_14, workers, pop_change_5y,
       mp_elderly, mp_child, mp_occupational, mp_general, priority_score,
       priority_rank, stability, unstable, driver, package, action, ml4_rule, run_date"""
    f = clustering.LAST_FEATURES
    if f is None or profile is None:
        raise RuntimeError("run clustering_aucc.run_ml4() first (and it must return a profile)")
    da = dim_area[["unit_code", "dist_to_kmch_km", "catchment_tier"]].copy()
    da["dist_km"] = pd.to_numeric(da.pop("dist_to_kmch_km"), errors="coerce")
    A = f.merge(da, on="unit_code", how="left")
    A = A.merge(profile[["unit_code", "profile_name", "unstable"]], on="unit_code", how="left")
    A["in_service"] = A["catchment_tier"].isin(SERVICE_TIERS)
    A["pop_total"] = A["pop_ref"]
    scale = 100.0 if A["pct60"].max() > 1.5 else 1.0          # pct60/pct014 stored as % or as a fraction
    A["pop_60p"] = A["pct60"] / scale * A["pop_denom"]
    A["pop_0_14"] = A["pct014"] / scale * A["pop_denom"]
    A["access_w"] = gauss_decay(A["dist_km"].values)
    for col, n_col in [("mp_elderly", "pop_60p"), ("mp_child", "pop_0_14"),
                       ("mp_occupational", "workers"), ("mp_general", "pop_total")]:
        A[col] = A[n_col] * A["access_w"]

    S = A["in_service"] & A["cluster_id"].ne("no_data") & A["mp_general"].notna() & A["pop_change_5y"].notna()
    A["priority_score"] = np.nan
    A.loc[S, "priority_score"] = (50 * _minmax(np.log1p(A.loc[S, "mp_general"]))
                                  + 50 * _minmax(A.loc[S, "pop_change_5y"])).round(1)
    A["priority_rank"] = A["priority_score"].rank(ascending=False, method="first")

    zc = [c for c in A.columns if c.startswith("z_")]
    A["driver"] = [DRIVER.get(r[zc].astype(float).abs().idxmax()[2:], "") if r[zc].notna().all() else None
                   for _, r in A.iterrows()]
    A = A.merge(_labels_wide(labels), on="unit_code", how="left")
    A["unstable"] = A["unstable"].fillna(False).astype(bool)
    A["package"] = A["cluster_id"].map(PACKAGE)
    A["action"] = [_action(r) if r.cluster_id != "no_data" else None for _, r in A.iterrows()]
    A["ml4_rule"] = config.ML4_RULE
    A["run_date"] = config.RUN_DATE

    cols = ["unit_code", "cluster_id", "profile_name", "dist_km", "catchment_tier", "in_service", "access_w",
            "pop_total", "pop_60p", "pop_0_14", "workers", "pop_change_5y", "mp_elderly", "mp_child",
            "mp_occupational", "mp_general", "priority_score", "priority_rank", "stability", "unstable",
            "driver", "package", "action", "ml4_rule", "run_date"]
    out = A[cols].copy()
    for c in ["access_w", "pop_change_5y"]:
        out[c] = out[c].round(4)
    for c in ["mp_elderly", "mp_child", "mp_occupational", "mp_general", "pop_60p", "pop_0_14", "dist_km"]:
        out[c] = out[c].round(1)
    s = out[out.in_service]
    print(f"[priority-aucc] service area {len(s)} units | top 4: "
          + ", ".join(s.nsmallest(4, "priority_rank")["unit_code"].astype(str)))
    print("[priority-aucc] actions (service area):", s["action"].value_counts().to_dict())
    return out
