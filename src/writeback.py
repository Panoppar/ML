"""Writes the rule-based LONG labels and (if available) the ML4 cluster
profile back into clinical-dwh's gold schema, gated on combine_qc.qc_gate()
-- ports the source notebook's own non-negotiable "don't send to DW if the
crosswalk has unmatched rows or D3 data is missing" rule as a hard abort,
not a warning."""

import config
from combine_qc import qc_gate


class QCGateFailure(RuntimeError):
    pass


def _null_safe(v):
    """pandas silently turns None into NaN when a DataFrame column mixes
    None with numbers (e.g. criterion_value, data_year) -- pymysql can
    write a real None as NULL but rejects a literal NaN float outright."""
    if v is None:
        return None
    if isinstance(v, float) and v != v:
        return None
    return v


def write_long(conn, long_df, dim_area) -> int:
    area_key_by_unit = dim_area.set_index("unit_code")["area_key"].to_dict()
    rows = []
    for r in long_df.itertuples(index=False):
        area_key = area_key_by_unit.get(r.unit_code)
        if area_key is None:
            continue
        rows.append((
            area_key, r.axis, r.rule_id, r.label, _null_safe(r.criterion_value), r.threshold,
            r.criterion_detail, r.method, r.source_level, r.source_id, _null_safe(r.data_year),
            config.RULE_VERSION, config.RUN_DATE,
        ))
    # INSERT IGNORE, not ON DUPLICATE KEY UPDATE: kmch_ml_rw is deliberately
    # granted INSERT only (no UPDATE) -- write-back is append-only history
    # by design, so a same-day re-run should no-op on the duplicate
    # (area_key, rule_id, run_date) key, not silently rewrite it.
    insert_sql = (
        "INSERT IGNORE INTO ml_area_community_type "
        "(area_key, axis, rule_id, label, criterion_value, threshold, criterion_detail, "
        "method, source_level, source_id, data_year, rule_version, run_date) "
        "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)"
    )
    with conn.cursor() as cur:
        cur.executemany(insert_sql, rows)
    conn.commit()
    return len(rows)


def write_profile(conn, profile_df, dim_area) -> int:
    if profile_df is None or profile_df.empty:
        print("[writeback] ml4 profile: no stable k found this run, skipping area_profile_cluster")
        return 0
    area_key_by_unit = dim_area.set_index("unit_code")["area_key"].to_dict()
    rows = []
    for r in profile_df.itertuples(index=False):
        area_key = area_key_by_unit.get(r.unit_code)
        if area_key is None:
            continue
        rows.append((
            area_key, r.cluster_id, r.profile_name, _null_safe(r.dist_to_centroid), _null_safe(r.second_nearest_gap),
            _null_safe(r.stability), bool(r.unstable), int(r.k), r.algorithm, int(r.seed), r.feature_version,
            r.ml4_rule, r.status, r.run_date,
        ))
    insert_sql = (
        "INSERT IGNORE INTO ml_area_profile_cluster "
        "(area_key, cluster_id, profile_name, dist_to_centroid, second_nearest_gap, stability, "
        "unstable, k, algorithm, seed, feature_version, ml4_rule, status, run_date) "
        "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)"
    )
    with conn.cursor() as cur:
        cur.executemany(insert_sql, rows)
    conn.commit()
    return len(rows)


def write_priority(conn, priority_df, dim_area) -> int:
    if priority_df is None or priority_df.empty:
        print("[writeback] ml4_area_priority: no AUCC-R1 profile this run, skipping")
        return 0
    area_key_by_unit = dim_area.set_index("unit_code")["area_key"].to_dict()
    rows = []
    for r in priority_df.itertuples(index=False):
        area_key = area_key_by_unit.get(r.unit_code)
        if area_key is None:
            continue
        rows.append((
            area_key, r.cluster_id, r.profile_name, _null_safe(r.dist_km), r.catchment_tier,
            bool(r.in_service), _null_safe(r.access_w), _null_safe(r.pop_total), _null_safe(r.pop_60p),
            _null_safe(r.pop_0_14), _null_safe(r.workers), _null_safe(r.pop_change_5y),
            _null_safe(r.mp_elderly), _null_safe(r.mp_child), _null_safe(r.mp_occupational),
            _null_safe(r.mp_general), _null_safe(r.priority_score), _null_safe(r.priority_rank),
            _null_safe(r.stability), bool(r.unstable), r.driver, r.package, r.action,
            r.ml4_rule, r.run_date,
        ))
    # Same INSERT IGNORE, append-only pattern as write_profile -- kmch_ml_rw
    # is granted INSERT-only on this table too (sql/00_init_schemas_and_grants.sql).
    insert_sql = (
        "INSERT IGNORE INTO ml4_area_priority "
        "(area_key, cluster_id, profile_name, dist_km, catchment_tier, in_service, access_w, "
        "pop_total, pop_60p, pop_0_14, workers, pop_change_5y, mp_elderly, mp_child, mp_occupational, "
        "mp_general, priority_score, priority_rank, stability, unstable, driver, package, action, "
        "ml4_rule, run_date) "
        "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)"
    )
    with conn.cursor() as cur:
        cur.executemany(insert_sql, rows)
    conn.commit()
    return len(rows)


def run(conn, long_df, profile_df, dim_area, priority_df=None) -> None:
    ok, reasons = qc_gate(long_df)
    if not ok:
        raise QCGateFailure("QC gate failed, not writing to DW: " + "; ".join(reasons))

    n_long = write_long(conn, long_df, dim_area)
    print(f"[writeback] ml_area_community_type: {n_long} rows (run_date={config.RUN_DATE})")

    n_profile = write_profile(conn, profile_df, dim_area)
    if n_profile:
        print(f"[writeback] ml_area_profile_cluster: {n_profile} rows (run_date={config.RUN_DATE})")

    n_priority = write_priority(conn, priority_df, dim_area)
    if n_priority:
        print(f"[writeback] ml4_area_priority: {n_priority} rows (run_date={config.RUN_DATE})")
