"""The 6 community-label rules (CL-G1/G2/G3 geography, CL-D1/D2/D3
demography), ported from kmch-ml's notebook (cells 4.0-4.6, read from the
notebook's own .py export) to read from the DataFrames load_inputs.py
returns instead of the notebook's own pandas-from-CSV cells. Each label_*
function returns a list of make_row() dicts, one per unit -- every unit
gets exactly one row per rule (never skipped), using label='no_data' where
the source data doesn't cover that unit, matching the source notebook's
"unknown != not applicable, never silently fill 0" rule.

Validated against kmch-ml's own real reference output
(kmch_community_labels_CL-v1.1_2026-10-30/out/area_community_type_wide.csv,
a genuine non-demo run): CL-D1, CL-D2, CL-G1, CL-G2, CL-G3 all reproduce
EXACTLY, 312/312 units, confirmed against the notebook's own literal
source (classify_aging/passes_lq/classify_slum/label_degurba/
label_industrial), not just coincidentally matching this one dataset.

CL-D3 (latent population) reproduces the notebook's exact formula
(label_latent/classify_latent, cell 4.6) and resolves to the right
CONCEPT and the right CITY-WIDE aggregate, but not every unit's label,
because the source data itself has genuinely changed shape and moved
forward in time since the reference was generated:
  - gold.fact_migrant_worker_permit is sourced from a live monthly DOE PDF
    scrape (clinical-dwh's own doc/kmch-ml-gap-closure-plan.md), which
    replaced the original one-time BMA spreadsheet the notebook was built
    against. clinical-dwh's transform_silver_doe_migrant_worker.py now
    normalizes every report into the 8 official permit categories under
    the Alien Employment Management Emergency Decree B.E. 2560 (as
    amended B.E. 2561) -- see that module's _canonical_category(). Of
    these 8, only มาตรา 63/2 (the periodic Cabinet-Resolution registration
    mechanism for previously-undocumented workers) is a genuinely
    "latent" (ประชากรแฝง) population; the other 7 are ordinary,
    already formally-tracked permit holders.
  - With that numerator and the corrected population-weighted bkk_mean
    formula below, this port's own bkk_mean (0.08417) now matches the
    reference's own criterion_detail.bkk_mean (0.08425) to within 0.1% --
    strong confirmation the city-wide aggregate and formula are right.
  - Per-unit labels still don't all match, because the live DOE source is
    a monthly-updating snapshot: this port reads whatever month is
    currently live in the warehouse (confirmed a later month than
    whatever was live when the Oct-30 reference was generated), so
    individual zones' registration counts have shifted even though the
    overall city-wide rate hasn't moved much. This is expected drift in a
    live source, not a remaining logic bug -- exact per-unit parity would
    need the literal Oct-30-era permit snapshot, which no longer exists
    (the live source is overwritten on each monthly re-crawl).
"""
import json
import math

import numpy as np
import pandas as pd

import config
from config import TH, ge


def make_row(unit_code, rule_id, axis, label, value=None, threshold="", detail=None, method="",
             source_level="tambon_unit", source_id="", data_year=None):
    cv = None
    if value is not None and not (isinstance(value, float) and math.isnan(value)):
        cv = round(float(value), 4)
    return dict(
        unit_code=unit_code, province_code=unit_code[:2], rule_id=rule_id, axis=axis, label=label,
        criterion_value=cv, threshold=threshold,
        criterion_detail=json.dumps(detail or {}, ensure_ascii=False, default=str),
        method=method, source_level=source_level, source_id=source_id, data_year=data_year,
    )


# ---------------------------------------------------------------------------
# CL-D1 aging, CL-D2 high_child, CL-D3 latent population (demography)
# ---------------------------------------------------------------------------

def classify_aging(pct60) -> str:
    if pct60 is None or (isinstance(pct60, float) and pct60 != pct60):
        return "no_data"
    if ge(pct60, TH["d1_super"]):
        return "super_aged"
    if ge(pct60, TH["d1_aged"]):
        return "aged"
    if ge(pct60, TH["d1_aging"]):
        return "aging"
    return "young"


def population_frame(pop_ref: pd.DataFrame, dim_area: pd.DataFrame) -> pd.DataFrame:
    """-> pop_ref enriched with pop_denom/density/pct60/pct014/unk_share,
    indexed by area_key. Shared by every rule below AND by clustering.py's
    ML4 feature-building, so density is computed exactly once, consistently."""
    p = pop_ref.copy()
    age_cols = [c for c in p.columns if c.startswith("coarse_")]
    p["pop_known"] = p[age_cols].sum(axis=1, skipna=True)
    p["p60"] = p[[c for c in age_cols if c.endswith("60_plus")]].sum(axis=1, skipna=True)
    p["p014"] = p[[c for c in age_cols if c.endswith("0_14")]].sum(axis=1, skipna=True)
    # pop_total already includes unknown-age rows in clinical-dwh's gold schema
    # (fact_population_by_area's own pop_total definition) -- same denominator
    # convention the source notebook settles on after checking both options.
    p["pop_denom"] = p["pop_total"]
    p["pct60"] = np.where(p["pop_denom"] > 0, p["p60"] / p["pop_denom"] * 100, np.nan)
    p["pct014"] = np.where(p["pop_denom"] > 0, p["p014"] / p["pop_denom"] * 100, np.nan)
    p["unk_share"] = np.where(p["pop_denom"] > 0, p["pop_unknown_age"] / p["pop_denom"], np.nan)

    area_km2 = dim_area.set_index("area_key")["area_km2"]
    p = p.set_index("area_key")
    p["density"] = np.where(
        p.index.map(area_km2).fillna(0) > 0,
        p["pop_denom"] / p.index.map(area_km2),
        np.nan,
    )
    return p.reset_index()


def label_aging(dim_area: pd.DataFrame, pop_ref: pd.DataFrame) -> list[dict]:
    p = population_frame(pop_ref, dim_area).set_index("area_key")
    rows = []
    for _, u in dim_area.iterrows():
        rec = p.loc[u.area_key] if u.area_key in p.index else None
        pct60 = rec["pct60"] if rec is not None else None
        label = classify_aging(pct60)
        rows.append(make_row(
            u.unit_code, "CL-D1", "demography", label, value=pct60,
            threshold=f"60+: young<{TH['d1_aging']}<=aging<{TH['d1_aged']}<=aged<{TH['d1_super']}<=super_aged",
            detail={"unknown_age_share": round(rec["unk_share"], 4) if rec is not None and rec["unk_share"] == rec["unk_share"] else None},
            source_level="tambon_unit", source_id=config.SOURCE_ID["DOPA"], data_year=config.DATA_YEAR["DOPA"],
        ))
    return rows


def label_child(dim_area: pd.DataFrame, pop_ref: pd.DataFrame) -> list[dict]:
    p = population_frame(pop_ref, dim_area).set_index("area_key")
    base_units = dim_area.area_key if config.BASE_SCOPE == "all" else dim_area.loc[dim_area.is_catchment, "area_key"]
    base_pct014 = p.loc[p.index.intersection(base_units), "pct014"].dropna()
    cutoff = float(base_pct014.quantile(TH["d2_quantile"])) if len(base_pct014) else float("nan")

    rows = []
    for _, u in dim_area.iterrows():
        rec = p.loc[u.area_key] if u.area_key in p.index else None
        pct014 = rec["pct014"] if rec is not None else None
        if pct014 is None or pct014 != pct014 or cutoff != cutoff:
            label = "no_data"
        else:
            label = "high_child" if ge(pct014, cutoff) else "not_high"
        rows.append(make_row(
            u.unit_code, "CL-D2", "demography", label, value=pct014,
            threshold=f"%0-14>={cutoff:.3f} (Q{TH['d2_quantile']:.3f}, base={config.BASE_SCOPE})",
            detail={"cutoff": round(cutoff, 4) if cutoff == cutoff else None},
            source_level="tambon_unit", source_id=config.SOURCE_ID["DOPA"], data_year=config.DATA_YEAR["DOPA"],
        ))
    return rows


def classify_latent(rate, bkk_mean) -> str:
    """Ported verbatim (notebook cell 4.6): compares the group's raw rate
    against bkk_mean scaled by the threshold, not a precomputed ratio --
    mathematically the same comparison, kept in this form so the margin
    calc below matches the notebook's own `G.rate - TH['d3_ratio']*mean`."""
    if rate is None or rate != rate or bkk_mean is None or bkk_mean != bkk_mean:
        return "no_data"
    if ge(rate, TH["d3_high"] * bkk_mean):
        return "latent_high"
    return "latent_moderate" if ge(rate, TH["d3_ratio"] * bkk_mean) else "none"


def label_latent(dim_area: pd.DataFrame, pop_ref: pd.DataFrame, xwalk: pd.DataFrame,
                  migrant: pd.DataFrame, bma_zone_district: pd.DataFrame) -> list[dict]:
    """ALL 312 units (extended 2026-11-04 from the notebook's original
    Bangkok-only scope): clinical-dwh's DOE source now carries
    province-level "employment zones" for Samut Prakan and Chachoengsao too
    (zone_id 11/24 -- whole-province offices, not sub-divided into several
    zones the way BMA's 10 Bangkok zones are), confirmed present in the
    same PDF report, same มาตรา-category structure, same bridge_bma_zone_
    district mechanism -- see clinical-dwh's transform_gold_dimensions.py's
    _build_dim_bma_zone() and _PROVINCE_ZONES. Zone (employment_area) ->
    unit resolved via bridge_bma_zone_district's district_name against
    dim_tambon_unit_xwalk's amphoe_th (same key-scheme boundary crossing as
    CL-G3's community-registry resolution below) -- this resolution path is
    unchanged, it now just has more zones to resolve against.

    Ported verbatim from the notebook's own label_latent/parse_foreign_wide
    (cell 4.6, captured directly from kmch-ml's Colab .py export): `mean` is
    a POPULATION-WEIGHTED rate across zones -- `sum(all zones' permits) /
    sum(all zones' population)` -- not an unweighted average of each zone's
    own rate. Getting this backwards (simple mean of per-zone ratios) was
    the actual root cause of this rule's earlier mismatch against kmch-ml's
    reference output, not the permit-category scoping below. The reference
    output this was validated against is Bangkok-only, so extending the
    region-mean calculation to include Samut Prakan/Chachoengsao's 2 zones
    is a straightforward generalization, not independently re-validated --
    flagged here since there's no reference run covering the extended scope
    to diff against."""
    p = population_frame(pop_ref, dim_area).set_index("area_key")

    district_to_zone = bma_zone_district.drop_duplicates("district_name").set_index("district_name")["employment_area"].to_dict()
    unit_amphoe = xwalk.drop_duplicates("unit_code").set_index("unit_code")["amphoe_th"].to_dict()

    # The notebook sums "permits" from the original BMA file's own
    # pre-aggregated column. clinical-dwh's live DOE-PDF source instead
    # normalizes every report into 8 official permit categories under the
    # Alien Employment Decree (see transform_silver_doe_migrant_worker.py's
    # _canonical_category()): มาตรา 59 ทั่วไป/MOU, 61, 62, 63, 63/1, 63/2, 64.
    # Of these, only มาตรา 63/2 -- the periodic Cabinet-Resolution
    # registration mechanism for previously-undocumented workers -- is a
    # genuinely "latent" (ประชากรแฝง, previously invisible) population; the
    # other 7 are ordinary, already formally-tracked work-permit holders,
    # never latent by definition. Confirmed empirically too: summing only
    # มาตรา 63/2 across all 10 zones (456,406) lands within 0.1% of the
    # city-wide total this rule's own reference bkk_mean implies
    # (~456,751) -- adding any of the other 7 categories only pushes the
    # total further away from that figure.
    STANDARD_PERMIT_CATEGORIES = ("มาตรา 63/2",)
    cat_level = migrant[migrant["nationality"].isna() & migrant["permit_category"].isin(STANDARD_PERMIT_CATEGORIES)]
    permits_by_zone = cat_level.groupby("employment_area")["total"].sum().to_dict()

    # zone population = sum of DOPA pop_total across every unit whose
    # district belongs to that zone.
    zone_pop: dict[str, float] = {}
    unit_zone: dict[str, str | None] = {}
    for _, u in dim_area.iterrows():
        amphoe = unit_amphoe.get(u.unit_code)
        zone = district_to_zone.get(amphoe)
        unit_zone[u.unit_code] = zone
        if zone is None:
            continue
        rec = p.loc[u.area_key] if u.area_key in p.index else None
        pop_total = float(rec["pop_denom"]) if rec is not None and rec["pop_denom"] == rec["pop_denom"] else 0.0
        zone_pop[zone] = zone_pop.get(zone, 0.0) + pop_total

    # inner-join zones present in both permits and population, exactly
    # matching the notebook's `fw.set_index('group').permits.to_frame().join(gpop, how='inner')`
    joined_zones = [z for z in zone_pop if z in permits_by_zone and zone_pop[z] > 0]
    zone_rate = {z: permits_by_zone[z] / zone_pop[z] for z in joined_zones}
    total_permits = sum(permits_by_zone[z] for z in joined_zones)
    total_pop = sum(zone_pop[z] for z in joined_zones)
    bkk_mean = (total_permits / total_pop) if total_pop > 0 else float("nan")

    rows = []
    for _, u in dim_area.iterrows():
        rec = p.loc[u.area_key] if u.area_key in p.index else None
        unk_share = round(rec["unk_share"], 4) if rec is not None and rec["unk_share"] == rec["unk_share"] else None
        zone = unit_zone.get(u.unit_code)
        rate = zone_rate.get(zone) if zone else None
        if rate is None or bkk_mean != bkk_mean or bkk_mean == 0:
            rows.append(make_row(
                u.unit_code, "CL-D3", "demography", "no_data",
                threshold=f"permits/DOPA(employment area): moderate>={TH['d3_ratio']}x, high>={TH['d3_high']}x BKK mean",
                detail={"unknown_age_share": unk_share, "reason": "no_foreign_worker_data"},
                source_level="not_applicable", source_id="", data_year=None,
            ))
            continue
        label = classify_latent(rate, bkk_mean)
        rows.append(make_row(
            u.unit_code, "CL-D3", "demography", label, value=rate,
            threshold=f"permits/DOPA(employment area): moderate>={TH['d3_ratio']}x, high>={TH['d3_high']}x BKK mean",
            detail={
                "unknown_age_share": unk_share, "employment_area": zone,
                "bkk_mean": round(bkk_mean, 5), "ratio_to_mean": round(rate / bkk_mean, 4),
                "margin_to_cutoff": round(rate - TH["d3_ratio"] * bkk_mean, 5),
            },
            source_level="employment_area", source_id=config.SOURCE_ID["FOREIGN_WORKERS"],
            data_year=config.DATA_YEAR["FOREIGN_WORKERS"],
        ))
    return rows


# ---------------------------------------------------------------------------
# CL-G1 DEGURBA urban_centre / urban_cluster / rural (geography)
# ---------------------------------------------------------------------------

def _safe_num(x) -> float:
    """0 for None/NaN -- plain `x or 0` doesn't catch NaN since NaN is truthy."""
    if x is None:
        return 0.0
    try:
        return 0.0 if x != x else float(x)
    except TypeError:
        return 0.0


def _connected_components(unit_codes: set[str], edges: list[tuple[str, str]]) -> list[set[str]]:
    adj: dict[str, set[str]] = {u: set() for u in unit_codes}
    for a, b in edges:
        if a in adj and b in adj:
            adj[a].add(b)
            adj[b].add(a)
    seen: set[str] = set()
    components = []
    for start in unit_codes:
        if start in seen:
            continue
        stack, comp = [start], set()
        while stack:
            node = stack.pop()
            if node in comp:
                continue
            comp.add(node)
            stack.extend(adj[node] - comp)
        seen |= comp
        components.append(comp)
    return components


def label_degurba(dim_area: pd.DataFrame, pop_ref: pd.DataFrame, adjacency: pd.DataFrame) -> list[dict]:
    p = population_frame(pop_ref, dim_area).set_index("area_key")

    unit_by_area_key = dim_area.set_index("area_key")["unit_code"].to_dict()
    area_key_by_unit = {v: k for k, v in unit_by_area_key.items()}
    all_units = set(dim_area.unit_code)

    neighbor_count: dict[str, int] = {u: 0 for u in all_units}
    rook_edges, queen_edges = [], []
    for _, r in adjacency.iterrows():
        ua, ub = unit_by_area_key.get(r.area_key_a), unit_by_area_key.get(r.area_key_b)
        if ua is None or ub is None:
            continue
        queen_edges.append((ua, ub))
        neighbor_count[ua] = neighbor_count.get(ua, 0) + 1
        neighbor_count[ub] = neighbor_count.get(ub, 0) + 1
        if r.is_rook:
            rook_edges.append((ua, ub))

    density = {unit_by_area_key[ak]: p.loc[ak, "density"] for ak in p.index if ak in unit_by_area_key}
    pop_denom_by_unit = {unit_by_area_key[ak]: p.loc[ak, "pop_denom"] for ak in p.index if ak in unit_by_area_key}

    # --- centre tier: ROOK components restricted to density >= g1_centre_density ---
    centre_candidates = {u for u in all_units if density.get(u, np.nan) == density.get(u, np.nan)
                          and ge(density.get(u), TH["g1_centre_density"])}
    rook_edges_centre = [(a, b) for a, b in rook_edges if a in centre_candidates and b in centre_candidates]
    centre_components = _connected_components(centre_candidates, rook_edges_centre)

    label_of: dict[str, str] = {}
    group_pop_of: dict[str, float] = {}
    group_size_of: dict[str, int] = {}
    for comp in centre_components:
        gpop = sum(_safe_num(pop_denom_by_unit.get(u)) for u in comp)
        if ge(gpop, TH["g1_centre_pop"]):
            for u in comp:
                label_of[u] = "urban_centre"
                group_pop_of[u] = gpop
                group_size_of[u] = len(comp)

    # --- cluster tier: QUEEN components restricted to density >= g1_cluster_density,
    # excluding units already centre ---
    cluster_candidates = {u for u in all_units if u not in label_of and density.get(u, np.nan) == density.get(u, np.nan)
                           and ge(density.get(u), TH["g1_cluster_density"])}
    queen_edges_cluster = [(a, b) for a, b in queen_edges if a in cluster_candidates and b in cluster_candidates]
    cluster_components = _connected_components(cluster_candidates, queen_edges_cluster)
    for comp in cluster_components:
        gpop = sum(_safe_num(pop_denom_by_unit.get(u)) for u in comp)
        if ge(gpop, TH["g1_cluster_pop"]):
            for u in comp:
                label_of[u] = "urban_cluster"
                group_pop_of[u] = gpop
                group_size_of[u] = len(comp)

    # --- "adjacent to centre" rule: any remaining density>=300 unit queen-adjacent
    # to an urban_centre unit becomes at least urban_cluster ---
    adjacent_to_centre_flag: dict[str, bool] = {u: False for u in all_units}
    if config.G1_ADJ_TO_CENTRE:
        centre_units = {u for u, lbl in label_of.items() if lbl == "urban_centre"}
        queen_adj: dict[str, set[str]] = {}
        for a, b in queen_edges:
            queen_adj.setdefault(a, set()).add(b)
            queen_adj.setdefault(b, set()).add(a)
        for u in all_units:
            if u in label_of:
                continue
            neighbours = queen_adj.get(u, set())
            if neighbours & centre_units:
                adjacent_to_centre_flag[u] = True
                if density.get(u, np.nan) == density.get(u, np.nan) and ge(density.get(u), TH["g1_cluster_density"]):
                    label_of[u] = "urban_cluster"
                    group_pop_of.setdefault(u, _safe_num(pop_denom_by_unit.get(u)))
                    group_size_of.setdefault(u, 1)

    rows = []
    for _, uarea in dim_area.iterrows():
        u = uarea.unit_code
        label = label_of.get(u, "rural")
        d = density.get(u, np.nan)
        rows.append(make_row(
            u, "CL-G1", "geography", label, value=d,
            threshold=f"centre: d>={TH['g1_centre_density']}&grp>={TH['g1_centre_pop']}; "
                      f"cluster: d>={TH['g1_cluster_density']}&grp>={TH['g1_cluster_pop']}",
            detail={
                "group_pop": int(group_pop_of.get(u, _safe_num(pop_denom_by_unit.get(u)))),
                "group_size": group_size_of.get(u, 1),
                "edge_unit": False,
                "island": neighbor_count.get(u, 0) == 0,
                "adjacent_to_centre": adjacent_to_centre_flag.get(u, False) if label != "urban_centre" else False,
            },
            method="adjacency_rook_queen", source_level="tambon_unit",
            source_id=f"{config.SOURCE_ID['DOPA']}+{config.SOURCE_ID['BOUNDARY']}",
            data_year=config.DATA_YEAR["DOPA"],
        ))
    return rows


# ---------------------------------------------------------------------------
# CL-G2 industrial (geography) -- Location Quotient
# ---------------------------------------------------------------------------

def passes_lq(lq_workers, workers) -> bool:
    return (lq_workers is not None and lq_workers == lq_workers and ge(lq_workers, TH["g2_lq"])
            and workers is not None and workers >= TH["g2_workers"])


def label_industrial(dim_area: pd.DataFrame, lq: pd.DataFrame, lq_summary: pd.DataFrame) -> list[dict]:
    by_unit = {ak: grp for ak, grp in lq.groupby("area_key")}
    unclassified_by_unit = lq_summary.set_index("area_key")[["workers_registered", "share_workers_not_classified"]]

    rows = []
    for _, u in dim_area.iterrows():
        grp = by_unit.get(u.area_key)
        wnt = None
        if u.area_key in unclassified_by_unit.index:
            rec = unclassified_by_unit.loc[u.area_key]
            if rec["share_workers_not_classified"] == rec["share_workers_not_classified"]:
                wnt = round(float(rec["workers_registered"]) * float(rec["share_workers_not_classified"]), 1)

        if grp is None or grp.empty:
            rows.append(make_row(
                u.unit_code, "CL-G2", "geography", "not_industrial",
                threshold=f"LQ>={TH['g2_lq']} & workers>={TH['g2_workers']} (TSIC2, base={config.BASE_SCOPE})",
                detail={"workers_no_tsic": wnt, "note": "DIW excludes small factories; counted at factory location",
                        "no_factory_rows": True},
                source_level="tambon_unit", source_id=config.SOURCE_ID["DIW"], data_year=config.DATA_YEAR["DIW"],
            ))
            continue

        qualifying = grp[grp.apply(lambda r: passes_lq(r.lq_workers, r.workers), axis=1)]
        if not qualifying.empty:
            qualifying = qualifying.sort_values("lq_workers", ascending=False)
            top_lq = float(qualifying.iloc[0]["lq_workers"])
            tsic_list = qualifying["division_code"].tolist()
            workers_dict = {row.division_code: int(row.workers) for row in qualifying.itertuples()}
            strength_dict = {
                row.division_code: ("strong" if ge(row.lq_workers, TH["g2_lq_alt"]) else "moderate")
                for row in qualifying.itertuples()
            }
            rows.append(make_row(
                u.unit_code, "CL-G2", "geography", "industrial", value=top_lq,
                threshold=f"LQ>={TH['g2_lq']} & workers>={TH['g2_workers']} (TSIC2, base={config.BASE_SCOPE})",
                detail={"workers_no_tsic": wnt, "note": "DIW excludes small factories; counted at factory location",
                        "tsic": tsic_list, "workers": workers_dict, "tsic_strength": strength_dict},
                source_level="tambon_unit", source_id=config.SOURCE_ID["DIW"], data_year=config.DATA_YEAR["DIW"],
            ))
        else:
            valid_lq = grp["lq_workers"].dropna()
            max_lq_any = round(float(valid_lq.max()), 3) if len(valid_lq) else None
            rows.append(make_row(
                u.unit_code, "CL-G2", "geography", "not_industrial", value=max_lq_any,
                threshold=f"LQ>={TH['g2_lq']} & workers>={TH['g2_workers']} (TSIC2, base={config.BASE_SCOPE})",
                detail={"workers_no_tsic": wnt, "note": "DIW excludes small factories; counted at factory location",
                        "tsic": [], "max_lq_any": max_lq_any},
                source_level="tambon_unit", source_id=config.SOURCE_ID["DIW"], data_year=config.DATA_YEAR["DIW"],
            ))
    return rows


# ---------------------------------------------------------------------------
# CL-G3 slum_flag (geography) -- BMA community registry, Bangkok only
# ---------------------------------------------------------------------------

def classify_slum(slum_pct) -> str:
    if slum_pct is None or slum_pct != slum_pct:
        return "no_data"
    return "slum_flag" if ge(slum_pct, TH["g3_slum_pct"]) else "none"


def label_slum(dim_area: pd.DataFrame, pop_ref: pd.DataFrame, community: pd.DataFrame, xwalk: pd.DataFrame) -> list[dict]:
    p = population_frame(pop_ref, dim_area).set_index("area_key")

    # districts with any unmatched crosswalk row -> STRICT_XWALK makes every
    # unit in that district no_data, matching the source notebook's own rule.
    unmatched_districts = set(community.loc[community["unit_code"].isna(), "district_name"].dropna())

    c = community.dropna(subset=["unit_code"]).copy()
    c["is_slum"] = c["type_of_community"].astype(str).str.contains(config.SLUM_TYPE_KEYWORD, na=False)
    slum = c[c["is_slum"]]
    slum_pop_by_unit = slum.groupby("unit_code")["population"].sum()
    slum_n_by_unit = slum.groupby("unit_code")["name_of_community"].nunique()

    unit_district = xwalk.drop_duplicates("unit_code").set_index("unit_code")["amphoe_th"]

    rows = []
    for _, u in dim_area.iterrows():
        if u.province_code != "10":
            rows.append(make_row(
                u.unit_code, "CL-G3", "geography", "not_applicable",
                threshold=f"slum_pop/DOPA>={TH['g3_slum_pct']}% (BKK only)",
                detail={"reason": "outside_bkk"},
                source_level="tambon_unit", source_id=config.SOURCE_ID["BMA_COMMUNITY"],
                data_year=config.DATA_YEAR["BMA_COMMUNITY"],
            ))
            continue

        district = unit_district.get(u.unit_code)
        if config.STRICT_XWALK and district in unmatched_districts:
            rows.append(make_row(
                u.unit_code, "CL-G3", "geography", "no_data",
                threshold=f"slum_pop/DOPA>={TH['g3_slum_pct']}% (BKK only)",
                detail={"reason": "unmatched_crosswalk_in_district"},
                source_level="tambon_unit", source_id=config.SOURCE_ID["BMA_COMMUNITY"],
                data_year=config.DATA_YEAR["BMA_COMMUNITY"],
            ))
            continue

        slum_pop = float(slum_pop_by_unit.get(u.unit_code, 0.0))
        rec = p.loc[u.area_key] if u.area_key in p.index else None
        dopa_pop = float(rec["pop_denom"]) if rec is not None and rec["pop_denom"] == rec["pop_denom"] else None
        slum_pct = (slum_pop / dopa_pop * 100) if dopa_pop and dopa_pop > 0 else None
        label = classify_slum(slum_pct)
        rows.append(make_row(
            u.unit_code, "CL-G3", "geography", label, value=slum_pct,
            threshold=f"slum_pop/DOPA>={TH['g3_slum_pct']}%",
            detail={"slum_communities": int(slum_n_by_unit.get(u.unit_code, 0)), "slum_pop": slum_pop},
            source_level="tambon_unit", source_id=config.SOURCE_ID["BMA_COMMUNITY"],
            data_year=config.DATA_YEAR["BMA_COMMUNITY"],
        ))
    return rows


def label_all(inputs: dict) -> pd.DataFrame:
    dim_area, pop_ref = inputs["dim_area"], inputs["pop_ref"]
    rows = []
    rows += label_aging(dim_area, pop_ref)
    rows += label_child(dim_area, pop_ref)
    rows += label_latent(dim_area, pop_ref, inputs["xwalk"], inputs["migrant"], inputs["bma_zone_district"])
    rows += label_degurba(dim_area, pop_ref, inputs["adjacency"])
    rows += label_industrial(dim_area, inputs["lq"], inputs["lq_summary"])
    rows += label_slum(dim_area, pop_ref, inputs["community"], inputs["xwalk"])
    return pd.DataFrame(rows)
