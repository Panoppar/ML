# Deploying kmch-ml community-labels

This project must run on the **same host/VM as kmch-bi**, after kmch-bi's
own `docker compose up` has created the `kmch-bi-net` network this project
joins (`DWH_NETWORK` in `.env`, see `docker-compose.yml`).

## One-time setup

1. `cp .env.example .env` and fill in the real `kmch_ml_rw` password (matches
   kmch-bi's `.env` `DWH_KMCH_ML_RW_PASSWORD`).
2. Confirm the network exists: `docker network ls | grep kmch-bi-net`
   (created automatically by kmch-bi's `docker compose up`).
3. Build the image once: `docker compose build ml-runner`.
4. Run it once by hand to confirm it works end-to-end:
   `docker compose run --rm ml-runner`

## Scheduling (daily, 2 AM)

This project deliberately has no in-container cron/daemon — `ml-runner` is a
one-shot, run-to-completion batch job (same convention as kmch-bi's own
`elt-runner`). Schedule it with a host-level crontab entry:

```
0 2 * * * cd /path/to/ML && docker compose run --rm ml-runner >> /var/log/kmch-ml.log 2>&1
```

Replace `/path/to/ML` with this project's actual path on the VM. Add with
`crontab -e`. Confirm kmch-bi's own public pipeline runs (and finishes)
before this job's 2 AM slot if both are scheduled on the same host, since
this project reads kmch-bi's gold tables and should see a consistent,
fully-rebuilt warehouse.

## What a run produces

Writes to `gold.ml_area_community_type` (append-only, one full label set per
`run_date`) and `gold.ml_area_profile_cluster` (same, only written when a
statistically stable cluster count `k` was found that run; the same goes for
`gold.ml4_area_priority`, which is built from that clustering). Both use AUCC-R1. Current-state
consumers (dashboards) should read `gold.vw_ml_area_community_type_wide`,
which always reflects only the latest `run_date`.

If a required input is empty (area units, or DOPA population for the
reference year), the run stops before labelling with exit code 2, writes
nothing, and names the missing table: run kmch-bi's public pipeline first.
If the run's own QC gate fails (crosswalk mostly unmatched, or migrant
worker permit data missing), it exits with code 1 and writes nothing —
check the log for the specific reason before re-running.
