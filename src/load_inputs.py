"""Pulls every input the community-labels pipeline needs directly from
clinical-dwh's gold schema, replacing kmch-ml's original Google Drive CSV/XLSX
exports. See the project plan's input-mapping table for the full
notebook-input -> Gold-source correspondence.

Deliberately never queries gold.fact_factory directly (raw per-factory rows,
carries factory_name -- a PII-hint column) -- CL-G2 (industrial) only reads
the pre-aggregated agg_industrial_concentration_by_unit* tables, matching the
source notebook's own boundary exactly (it never opened the raw DIW file
either)."""

import pandas as pd

import config
from db import fetch_df
from pii_guard import guard_pii


def load_dim_area(conn) -> pd.DataFrame:
    df = fetch_df(conn, """
        SELECT area_key, unit_code, unit_th, member_codes, province_code, amphoe_code,
               is_catchment, area_km2, centroid_lat, centroid_lon, catchment_tier, dist_to_kmch_km
        FROM dim_area
    """)
    df["is_catchment"] = df["is_catchment"].astype(bool)
    return df


def load_xwalk(conn) -> pd.DataFrame:
    return fetch_df(conn, """
        SELECT tambon_code, tambon_th, tambon_en, amphoe_code, amphoe_th, unit_code, is_split
        FROM dim_tambon_unit_xwalk
    """)


def load_adjacency(conn) -> pd.DataFrame:
    """-> one row per touching (area_key_a, area_key_b) pair, is_rook flag.
    Precomputed in clinical-dwh's Gold layer (gold.bridge_area_adjacency) --
    see that project's transform_gold_dimensions.py::_build_bridge_area_adjacency."""
    return fetch_df(conn, """
        SELECT area_key_a, area_key_b, shared_boundary_m, is_rook
        FROM bridge_area_adjacency
    """)


def load_population_ref_year(conn, year_be: int = config.REF_YEAR_BE) -> pd.DataFrame:
    df = fetch_df(conn, """
        SELECT f.area_key, d.year_be,
               f.coarse_male_0_14, f.coarse_female_0_14,
               f.coarse_male_15_59, f.coarse_female_15_59,
               f.coarse_male_60_plus, f.coarse_female_60_plus,
               f.pop_total, f.pop_unknown_age
        FROM fact_population_by_area f
        JOIN dim_date d ON d.date_key = f.date_key
        WHERE d.year_be = %s
    """, (year_be,))
    for c in df.columns:
        if c.startswith("coarse_") or c in ("pop_total", "pop_unknown_age"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def load_population_history(conn) -> pd.DataFrame:
    """-> one row per (unit, year) across every year clinical-dwh has landed
    (2560-2568 BE as of this port -- see that project's ingest_api_dopa_
    population.py). Used for ML4's population-growth-rate feature; the
    rule-based labels above only need the single REF_YEAR_BE snapshot from
    load_population_ref_year()."""
    df = fetch_df(conn, """
        SELECT f.area_key, d.year_be, f.pop_total
        FROM fact_population_by_area f
        JOIN dim_date d ON d.date_key = f.date_key
    """)
    df["pop_total"] = pd.to_numeric(df["pop_total"], errors="coerce")
    return df


def load_lq(conn) -> pd.DataFrame:
    """-> gold.agg_industrial_concentration_by_unit_division, matches
    kmch-ml's own track_c_lq.csv column-for-column (built for exactly this
    parity, see clinical-dwh/docs/06_kmch_ml_gap_closure_plan.md Gap 3)."""
    df = fetch_df(conn, """
        SELECT area_key, division_code, n_factories, workers, unit_factories, unit_workers,
               share_of_unit_workers, region_share_workers, lq_workers, lq_factories, small_n
        FROM agg_industrial_concentration_by_unit_division
    """)
    guard_pii(df, "agg_industrial_concentration_by_unit_division")
    for c in ("share_of_unit_workers", "region_share_workers", "lq_workers", "lq_factories"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["small_n"] = df["small_n"].astype(bool)
    return df


def load_lq_summary(conn) -> pd.DataFrame:
    """-> gold.agg_industrial_concentration_by_unit, matches kmch-ml's own
    track_c_unit_summary.csv."""
    df = fetch_df(conn, """
        SELECT area_key, factories_registered, workers_registered, factories_tsic2009_5digit,
               share_workers_not_classified, top_division_code, top_division_workers,
               top_division_lq, n_concentrated_divisions, industrial_concentration
        FROM agg_industrial_concentration_by_unit
    """)
    guard_pii(df, "agg_industrial_concentration_by_unit")
    return df


def load_community(conn) -> pd.DataFrame:
    """-> BMA community registry, subdistrict grain where resolved. Unit
    resolution (geo_key -> unit_code) done here via the same amphoe+tambon
    text-match pattern already used elsewhere in clinical-dwh for
    fact_factory.area_key -- dim_geography is name-keyed, dim_area/
    dim_tambon_unit_xwalk are code-keyed, so this join is unavoidable at the
    boundary between the two key schemes.

    fact_community_population carries multiple years of the SAME registry
    snapshot (landed repeatedly across re-crawls) -- filtered to the latest
    year here, otherwise a community's population gets summed once per
    landed year instead of once (confirmed live: a 3x inflation from 3
    landed years before this filter was added)."""
    df = fetch_df(conn, """
        SELECT g.geo_key, g.admin_level, g.district_name, g.subdistrict_name,
               f.date_key, d.year_be, f.name_of_community, f.type_of_community,
               f.population, f.male, f.female
        FROM fact_community_population f
        JOIN dim_geography g ON g.geo_key = f.geo_key
        JOIN dim_date d ON d.date_key = f.date_key
        WHERE f.date_key = (SELECT MAX(date_key) FROM fact_community_population)
    """)
    xwalk = fetch_df(conn, "SELECT DISTINCT amphoe_th, tambon_th, unit_code FROM dim_tambon_unit_xwalk")
    df = df.merge(
        xwalk, left_on=["district_name", "subdistrict_name"], right_on=["amphoe_th", "tambon_th"], how="left",
    )
    return df


def load_migrant_permits(conn) -> pd.DataFrame:
    """-> fact_migrant_worker_permit joined to dim_bma_zone's "พื้นที่ N" zone
    names, which match the notebook's own employment_area concept exactly
    (confirmed against a real reference output row: criterion_detail carried
    "employment_area": "พื้นที่ 8").

    fact_migrant_worker_permit now carries a ~19-month history (clinical-dwh's
    ingest_api_doe_migrant_worker.py walks every report currently published,
    not just the latest) -- filtered here to the single most recent
    (date_key, report_month_num) period, otherwise D3's permit totals would
    sum across every historical month instead of reading the current
    snapshot (same class of bug already found and fixed for the BMA
    community registry's own multi-year landing)."""
    return fetch_df(conn, """
        SELECT z.zone_key, z.zone_name_th AS employment_area, p.permit_category, p.nationality,
               p.total, p.male, p.female, d.year_be
        FROM fact_migrant_worker_permit p
        JOIN dim_bma_zone z ON z.zone_key = p.zone_key
        JOIN dim_date d ON d.date_key = p.date_key
        WHERE (p.date_key, p.report_month_num) = (
            SELECT date_key, report_month_num FROM fact_migrant_worker_permit
            ORDER BY date_key DESC, report_month_num DESC LIMIT 1
        )
    """)


def load_bma_zone_district(conn) -> pd.DataFrame:
    return fetch_df(conn, """
        SELECT b.zone_key, z.zone_name_th AS employment_area, b.district_name, b.geo_key
        FROM bridge_bma_zone_district b
        JOIN dim_bma_zone z ON z.zone_key = b.zone_key
    """)


def load_geography(conn) -> pd.DataFrame:
    return fetch_df(conn, """
        SELECT geo_key, admin_level, province_name, district_name, subdistrict_name, parent_geo_key
        FROM dim_geography
    """)


def load_all(conn) -> dict:
    return dict(
        dim_area=load_dim_area(conn),
        xwalk=load_xwalk(conn),
        adjacency=load_adjacency(conn),
        pop_ref=load_population_ref_year(conn),
        pop_history=load_population_history(conn),
        lq=load_lq(conn),
        lq_summary=load_lq_summary(conn),
        community=load_community(conn),
        migrant=load_migrant_permits(conn),
        bma_zone_district=load_bma_zone_district(conn),
        geography=load_geography(conn),
    )
