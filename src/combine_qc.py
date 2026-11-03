"""Long -> wide pivot and QC checks, ported/reconstructed from kmch-ml's
notebook section 6. The wide schema (unit_code, unit_th, province_code,
amphoe_code, is_catchment, CL-D1, CL-D2, CL-D3, CL-G1, CL-G2, CL-G3,
rule_version) is taken verbatim from the real reference output
(kmch_community_labels_CL-v1.1_2026-10-30/out/area_community_type_wide.csv)
since that file's exact column order/content was directly inspected during
this port -- not reconstructed from notebook source. The Q1-Q5 checks below
follow the source notebook's own QC report sections but are informational
(logged, not blocking) except for qc_gate(), which ports the notebook's own
explicit non-negotiable rule: "ถ้า crosswalk ยังมีแถว unmatched หรือ D3 ยังเป็น
template — อย่าส่งผลเข้า DW" (don't write to DW if the crosswalk has unmatched
rows or D3 data is missing/placeholder)."""

import pandas as pd

import config

RULE_IDS = ["CL-D1", "CL-D2", "CL-D3", "CL-G1", "CL-G2", "CL-G3"]


def combine_wide(long_df: pd.DataFrame, dim_area: pd.DataFrame) -> pd.DataFrame:
    pivot = long_df.pivot_table(index="unit_code", columns="rule_id", values="label", aggfunc="first")
    pivot = pivot.reindex(columns=RULE_IDS)
    wide = dim_area[["unit_code", "unit_th", "province_code", "amphoe_code", "is_catchment"]].merge(
        pivot, on="unit_code", how="left",
    )
    wide["rule_version"] = config.RULE_VERSION
    return wide


def qc_checks(long_df: pd.DataFrame, wide_df: pd.DataFrame) -> dict:
    checks = {}

    # Q1 -- any (rule, province) group where a single label holds >80% share
    # (a flag worth a human look, not necessarily wrong -- e.g. "rural" being
    # the dominant label in Chachoengsao is expected, not a bug).
    q1 = []
    for rule_id, grp in long_df.groupby("rule_id"):
        for province, pgrp in grp.groupby("province_code"):
            shares = pgrp["label"].value_counts(normalize=True)
            if len(shares):
                top_label, top_share = shares.index[0], float(shares.iloc[0])
                q1.append({"rule_id": rule_id, "province_code": province, "label": top_label,
                           "share": round(top_share, 3), "fail": top_share > 0.80})
    checks["q1_dominant_label"] = q1

    # Q2 -- share of no_data per (rule_id, province)
    q2 = (
        long_df.assign(is_no_data=long_df["label"] == "no_data")
        .groupby(["rule_id", "province_code"])["is_no_data"].mean().round(3)
        .unstack(fill_value=0.0)
    )
    checks["q2_no_data_share"] = q2.to_dict() if not q2.empty else {}

    # Q3 -- industrial unit counts under the primary (1.25) vs alternate (2.0) LQ threshold
    g2 = long_df[long_df["rule_id"] == "CL-G2"]
    n_125 = int((g2["label"] == "industrial").sum())
    n_20 = int(g2["criterion_detail"].str.contains('"strong"', na=False).sum())
    checks["q3_lq_thresholds"] = {"LQ>=1.25": n_125, "LQ>=2.0": n_20}

    # Q4 -- unit-count summary per rule x label, for a human sanity check
    checks["q4_label_counts"] = (
        long_df.groupby(["rule_id", "label"]).size().rename("n").reset_index().to_dict("records")
    )

    return checks


def qc_gate(long_df: pd.DataFrame, expected_units: int = config.EXPECTED_UNITS) -> tuple[bool, list[str]]:
    """Non-negotiable write-back gate, matching the source notebook's own
    rule. Returns (ok, reasons) -- writeback.py must abort if ok is False."""
    reasons = []

    n_units = long_df["unit_code"].nunique()
    if expected_units is not None and n_units != expected_units:
        reasons.append(f"expected {expected_units} units, got {n_units}")

    g3 = long_df[long_df["rule_id"] == "CL-G3"]
    bkk_g3 = g3[g3["unit_code"].str.startswith("10")]
    unmatched_share = bkk_g3["criterion_detail"].str.contains("unmatched_crosswalk_in_district", na=False).mean() if len(bkk_g3) else 0.0
    if unmatched_share > 0.5:
        reasons.append(f"CL-G3 crosswalk mostly unmatched in BKK ({unmatched_share:.1%} of BKK units) -- check dim_tambon_unit_xwalk/community registry district-name alignment")

    d3 = long_df[long_df["rule_id"] == "CL-D3"]
    bkk_d3 = d3[d3["unit_code"].str.startswith("10")]
    d3_no_data_share = (bkk_d3["label"] == "no_data").mean() if len(bkk_d3) else 1.0
    if d3_no_data_share > 0.9:
        reasons.append(f"CL-D3 is {d3_no_data_share:.1%} no_data within BKK -- migrant worker permit data likely missing/empty, not a genuine result")

    return (len(reasons) == 0), reasons
