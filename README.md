# kmch-ml

<!-- kmch-stack:start -->
> Part of the **KMCH stack**. How the repos fit together: [stack overview](https://github.com/Panoppar/kmch-bi/blob/main/docs/stack.md). Related repos are listed at the end of this page.
<!-- kmch-stack:end -->

Machine-learning models on the kmch-bi data warehouse. It reads the warehouse's
`gold` tables and writes three append-only tables back:

| Table | What |
|---|---|
| `gold.ml_area_profile_cluster` | AUCC-R1 area profile clusters (k chosen each run by the gap statistic, 1–8; at k=6 named C1–C6 as in the paper) |
| `gold.ml_area_community_type` | Community type label per area (6 labels) |
| `gold.ml4_area_priority` | AUCC-R1 area priority |

Cluster numbers can change between runs: refer to clusters by their profile
name, not their number.

Run it after the warehouse's daily public run (it needs that run's population
data), e.g. at 02:00:

```
docker compose build ml-runner
docker compose run --rm ml-runner
```

It joins the warehouse's Docker network and signs in with the warehouse's
`kmch_ml_rw` account (set in this repo's `.env`). Deployment details: [DEPLOY.md](DEPLOY.md);
design notes: [docs/](docs/).

If the population data it needs is missing, it stops before writing anything
(exit code 2) and says which table to fill: run the warehouse's public
pipeline first.

## Branches: main is production, dev is for experiments

- `main` is deployment-ready: the `ml-runner` job, its tests (`tests/`, run
  inside the image by CI) and the docs. No notebooks, scratch scripts or
  default passwords.
- `dev` is `main` plus experiments: scratch validation scripts under `dev/`
  (see `dev/README.md` there).
- Work goes to `main` (feature branch → pull request); `main` is merged into
  `dev`, never the other way. CI fails if dev-only files reach `main`.

<!-- kmch-stack-repos:start -->
## Related repositories

Part of the KMCH stack; see the [stack overview](https://github.com/Panoppar/kmch-bi/blob/main/docs/stack.md) for how they fit together, ports and the order to start them in.

| Repo | What |
|---|---|
| [kmch-screening-frontend](https://github.com/Panoppar/kmch-screening-frontend) | Patient screening app (LINE LIFF) and satisfaction survey |
| [kmch-screening-backend](https://github.com/Panoppar/kmch-screening-backend) | Screening API |
| [kmch-screening-db](https://github.com/Panoppar/kmch-screening-db) | Screening database migrations (golang-migrate) |
| [kmch-screening-engine](https://github.com/Panoppar/kmch-screening-engine) | Shared scoring engine and types for the app and the API |
| [csvdyn](https://github.com/Panoppar/csvdyn) | Desktop app that de-identifies hospital CSV exports on the staff PC |
| [kmch-admin](https://github.com/Panoppar/kmch-admin) | Staff upload page: lands csvdyn output in the warehouse |
| [kmch-bi](https://github.com/Panoppar/kmch-bi) | Data warehouse (bronze/silver/gold), pipeline and Metabase dashboards |
| [ML](https://github.com/Panoppar/ML) (this repo) | Area clustering and priority models on the warehouse |
| [VM_Hardening](https://github.com/Panoppar/VM_Hardening) (private) | Front door (Caddy + Coraza WAF, HTTPS), monitoring and server hardening |
<!-- kmch-stack-repos:end -->
