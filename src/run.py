"""Entrypoint: load Gold inputs -> apply the 6 rule-based labels -> combine
long/wide + QC -> ML4 cluster profile -> write back to Gold. Mirrors
the warehouse's pipeline/run_pipeline.py orchestration style -- one script,
run to completion, clear phase-by-phase logging."""

import sys

import config
import db
import load_inputs
from clustering import run_ml4
from combine_qc import combine_wide, qc_checks
from labels import label_all, population_frame
from writeback import QCGateFailure, run as writeback_run
import clustering_aucc
import priority_aucc


# Inputs every rule and both clusterings need. Anything else may legitimately be
# empty (e.g. no migrant permits yet); these make the run meaningless if missing.
REQUIRED_INPUTS = {
    "dim_area": "gold.dim_area (area units): run the warehouse's public pipeline first",
    "pop_ref": f"gold.fact_population_by_area for reference year {config.REF_YEAR_BE} (DOPA population): "
               "run the warehouse's public pipeline, or check that DOPA's data for that year has landed",
    "pop_history": "gold.fact_population_by_area history (DOPA population): run the warehouse's public pipeline first",
}

# Exit codes for the scheduler: 1 = QC gate failed, 2 = required input missing.
EXIT_MISSING_INPUT = 2


def missing_inputs(inputs: dict) -> list[str]:
    """-> one message per required input that is absent or empty."""
    return [f"{name}: 0 rows -- needs {why}" for name, why in REQUIRED_INPUTS.items()
            if name not in inputs or inputs[name] is None or len(inputs[name]) == 0]


def main() -> None:
    conn = db.connect()

    print("=== LOAD: pulling inputs from gold schema ===")
    inputs = load_inputs.load_all(conn)
    for name, df in inputs.items():
        print(f"[load] {name}: {len(df)} rows")

    problems = missing_inputs(inputs)
    if problems:
        print("[run] STOPPED before labelling, nothing written -- required input missing:")
        for p in problems:
            print(f"[run]   {p}")
        conn.close()
        sys.exit(EXIT_MISSING_INPUT)

    print("\n=== LABEL: applying the 6 community-label rules ===")
    long_df = label_all(inputs)
    print(f"[label] area_community_type (long): {len(long_df)} rows")

    print("\n=== COMBINE + QC ===")
    wide_df = combine_wide(long_df, inputs["dim_area"])
    print(f"[combine] area_community_type_wide: {len(wide_df)} rows")
    checks = qc_checks(long_df, wide_df)
    for label, count in checks.get("q3_lq_thresholds", {}).items():
        print(f"[qc] Q3 {label}: {count}")

    print("\n=== ML4: cluster profile ===")
    pop_frame = population_frame(inputs["pop_ref"], inputs["dim_area"])
    profile_df = run_ml4(inputs["dim_area"], pop_frame, inputs["pop_history"], inputs["lq_summary"])
    if profile_df is not None:
        print(f"[ml4] area_profile_cluster: {len(profile_df)} rows, k={profile_df['k'].iloc[0]}")
    else:
        print("[ml4] no stable k found this run -- area_profile_cluster skipped")

    print("\n=== AUCC-R1: parallel clustering + priority (experimental, alongside ML4 above) ===")
    aucc_profile_df = clustering_aucc.run_ml4(inputs["dim_area"], pop_frame, inputs["pop_history"], inputs["lq_summary"])
    aucc_priority_df = None
    if aucc_profile_df is not None:
        print(f"[ml4-aucc] profile: {len(aucc_profile_df)} rows, k={aucc_profile_df['k'].iloc[0]}")
        aucc_priority_df = priority_aucc.run_priority(inputs["dim_area"], aucc_profile_df, labels=long_df)
    else:
        print("[ml4-aucc] no stable k found this run -- ml4_area_priority skipped")

    print("\n=== WRITEBACK ===")
    try:
        writeback_run(conn, long_df, profile_df, inputs["dim_area"], priority_df=aucc_priority_df)
    except QCGateFailure as e:
        print(f"[run] ABORTED: {e}")
        conn.close()
        sys.exit(1)

    conn.close()
    print("\n[run] completed successfully")


if __name__ == "__main__":
    main()
