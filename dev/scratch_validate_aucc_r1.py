"""Isolated validation of the AUCC-R1 patch (originally labeled ML4-R3 by
its own files -- renamed here since that tag collides with this repo's
already-documented ML4-R3, a different k=5/bootstrap-stability method).

Does NOT modify src/. Imports the patch's clustering.py/priority.py from
/patch (mounted read-only, placed first on sys.path) against this repo's
real config.py/db.py/load_inputs.py/labels.py, with the patch's extra
config knobs (GAP_B, NAME_Z, D0_KM, ...) monkeypatched onto the config
module at runtime instead of writing them into config.py.

Run via:
    docker compose run --rm -v "<patch-folder>:/patch:ro" \
        --entrypoint python ml-runner /app/scratch_validate_aucc_r1.py
(this script itself must also be bind-mounted in, or copied in by the
 compose command -- see shell wrapper)
"""
import sys

sys.path.insert(0, "/patch")  # patch's clustering.py / priority.py take priority over src's own

import db
import load_inputs
import config
from labels import population_frame

# ---- monkeypatch the AUCC-R1 config knobs onto config, without touching config.py ----
config.ML4_RULE = "AUCC-R1"  # was "ML4-R3" in the patch -- renamed, collides with our existing ML4-R3
config.ML4_STATUS = "validation_AUCC_R1"
config.K_RANGE = range(1, 9)  # patch needs k=1 (no-structure test) in range, our real K_RANGE starts at 2
config.GAP_B = 100
config.GAP_N_INIT = 10
config.ARI_MIN = 0.7
config.JACC_CLUSTER_MIN = 0.6
config.ARI_KM_WARD_MIN = 0.5
config.MIN_CLUSTER_SHARE = 0.05
config.NAME_Z = 0.5
config.NAME_MAX = 4
config.D0_KM = 30.0
# NOTE: config.N_INIT / N_BOOT / BOOT_N_INIT / SEED / UNIT_STAB_MIN already
# match the patch's required values (50/200/20/42/0.6) in our real config.py
# -- not overridden here, left as proof they're already consistent.

import clustering as aucc_clustering  # noqa: E402  (patch's clustering.py, from /patch)
import priority as aucc_priority  # noqa: E402  (patch's priority.py, from /patch)


def main():
    conn = db.connect()
    print("=== LOAD ===")
    inputs = load_inputs.load_all(conn)
    for name, df in inputs.items():
        print(f"[load] {name}: {len(df)} rows")

    pop_frame = population_frame(inputs["pop_ref"], inputs["dim_area"])

    # priority.py also needs dist_to_kmch_km on dim_area. load_dim_area()
    # already SELECTs catchment_tier (confirmed in src/load_inputs.py) --
    # only dist_to_kmch_km was actually missing. Fetch it directly here
    # rather than editing src/load_inputs.py for this validation run.
    extra = db.fetch_df(conn, "SELECT unit_code, dist_to_kmch_km FROM dim_area")
    inputs["dim_area"] = inputs["dim_area"].merge(extra, on="unit_code", how="left")

    print("\n=== AUCC-R1 clustering (patch's clustering.py) ===")
    profile = aucc_clustering.run_ml4(
        inputs["dim_area"], pop_frame, inputs["pop_history"], inputs["lq_summary"]
    )
    if profile is None:
        print("[validate] run_ml4 returned None (no cluster structure, or no k passed gates) -- stopping here")
        conn.close()
        return

    print(f"\n[validate] profile rows: {len(profile)}")
    print(profile["cluster_id"].value_counts().sort_index())

    print("\n=== AUCC-R1 priority (patch's priority.py) ===")
    # priority.py reads clustering.LAST_FEATURES -- must read it off the
    # patch's own clustering module (aucc_clustering), not our src/clustering.py.
    aucc_priority.clustering = aucc_clustering
    prio = aucc_priority.run_priority(inputs["dim_area"], profile, labels=None)
    print(f"\n[validate] priority rows: {len(prio)}, in_service: {int(prio['in_service'].sum())}")
    print(prio[prio.in_service].nsmallest(10, "priority_rank")[
        ["unit_code", "cluster_id", "priority_rank", "priority_score", "action"]
    ].to_string(index=False))

    conn.close()
    print("\n[validate] done -- compare k-selection table above against expected_k_selection.csv by eye")


if __name__ == "__main__":
    main()
