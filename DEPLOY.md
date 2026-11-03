# Deploying kmch-ml community-labels

This project must run on the **same host/VM as clinical-dwh**, after
clinical-dwh's own `docker compose up` has created the `clinical-dwh_cdw-net`
network this project joins (see `docker-compose.yml`).

## One-time setup

1. `cp .env.example .env` and fill in the real `kmch_ml_rw` password (matches
   `clinical-dwh/.env`'s `DWH_KMCH_ML_RW_PASSWORD`).
2. Confirm the network exists: `docker network ls | grep clinical-dwh_cdw-net`
   (created automatically by clinical-dwh's `docker compose up`).
3. Build the image once: `docker compose build ml-runner`.
4. Run it once by hand to confirm it works end-to-end:
   `docker compose run --rm ml-runner`

## Scheduling (daily, 2 AM)

This project deliberately has no in-container cron/daemon — `ml-runner` is a
one-shot, run-to-completion batch job (same convention as clinical-dwh's own
`elt-runner`). Schedule it with a host-level crontab entry:

```
0 2 * * * cd /path/to/ML && docker compose run --rm ml-runner >> /var/log/kmch-ml.log 2>&1
```

Replace `/path/to/ML` with this project's actual path on the VM. Add with
`crontab -e`. Confirm clinical-dwh's own ELT pipeline runs (and finishes)
before this job's 2 AM slot if both are scheduled on the same host, since
this project reads clinical-dwh's gold tables and should see a consistent,
fully-rebuilt warehouse.

## What a run produces

Writes to `gold.ml_area_community_type` (append-only, one full label set per
`run_date`) and `gold.ml_area_profile_cluster` (same, only written when a
statistically stable cluster count `k` was found that run). Current-state
consumers (dashboards) should read `gold.vw_ml_area_community_type_wide`,
which always reflects only the latest `run_date`.

If the run's own QC gate fails (crosswalk mostly unmatched, or migrant
worker permit data missing), the container exits non-zero and writes
nothing — check the log for the specific reason before re-running.
