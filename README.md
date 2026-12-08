# people-data-platform

An end-to-end people data pipeline on BigQuery and dbt. Real federal job postings become the requisitions of a fictional company; a synthetic workforce (in progress) will be generated on top, so recruiting and workforce metrics can be modeled, tested and checked against known answers.

## Real vs. synthetic

- **Real:** job postings, from the public [USAJOBS Historic JOA API](https://developer.usajobs.gov/) (no key required). Every posting in this project is a real announcement.
- **Synthetic (v2, not built yet):** everything about people: candidates, applications, hires, employees, promotions, transfers and exits. No real person's data is used anywhere.
- **Fictional company:** the postings of four Department of the Navy commands are reframed as the four business units of a defense engineering company (Ship Systems, Information Systems, Strategic Programs, Research). Federal fields are kept alongside the company-style ones, so every translation is traceable.

## Architecture

```
USAJOBS Historic JOA API
  │  Python loader: monthly windows, paging, retries, incremental with a 90-day lookback
  ▼
BigQuery raw (raw_usajobs)
  │  postings stored unchanged as JSON, append-only, partitioned by open month;
  │  load_log records every window's outcome
  ▼
dbt staging            latest version of each posting from successful loads only;
  │                    typed columns; bridge tables for locations, hiring paths, job series
  ▼
dbt seeds (mappings)   business units, job architecture, pay plan → level, audience,
  │                    clearance, openings, status, region; coverage-tested
  ▼
dbt intermediate       one row per company requisition with every mapping applied
  ▼
dbt marts              requisition dimensions and facts (next)
```

## Status

| Release | Scope | Status |
|---|---|---|
| v1 | Ingestion, raw layer, staging, mapping seeds, requisition models, tests and docs | In progress: everything through the intermediate model is built; marts next |
| v2 | Synthetic workforce (ATS and HRIS extracts with planted effects and injected data problems), funnel and workforce metrics, snapshots and incremental models | Designed |
| v3 | Row- and column-level security; job architecture owned in a Google Sheet and synced with Fivetran | Planned |

Current data: 327,739 Navy postings opened January 2017 to December 2026, of which 37,895 belong to the company's four commands.

## Design decisions worth reading

- **Append-only raw layer with a load log.** Loads never update or delete. Staging uses only rows whose load succeeded, so a partial or failed load can't leak into models. This rule was earned: one early load succeeded server-side but a client retry reported "already exists"; load jobs now use caller-chosen IDs and recover the real outcome instead of loading twice.
- **The company is a seed.** `map_agency_business_unit` lists the four commands; joining to it is the company filter. Staging keeps the full Navy, so widening the company is a one-line change.
- **Mappings live in version-controlled seeds with coverage tests.** If USAJOBS ever returns a status, clearance, hiring path, job series or pay grade with no mapping, the build fails instead of silently dropping rows.
- **Pay levels from data, not guesswork.** About 80% of company postings use demonstration-project pay bands rather than the General Schedule. `transform/analyses/pay_band_gs_equivalence.sql` matches each band's posted salaries to GS grades year by year; the result is a seed with a confidence label per row, and a test requires median salary to rise with every level (L1–L10).
- **Checked assumptions.** "Special authorities" looked like direct-hire (external) authority; reading 60 announcements showed it means preference programs (military spouses, veterans) on current-employee postings. Postings are therefore Open (open to the public) or Restricted, and internal vs. external will be decided per synthetic candidate, not per posting.
- **Translate only what's needed.** A federal field is mapped to a company concept only when a metric or the synthetic generator needs it; everything else stays as a documented raw field.

## What the real data is like

- `totalOpenings` mixes numbers, "Few/FEW/few", "Many" and blanks (blank on 39% of postings; mostly before 2023).
- `teleworkEligible` is "N" on every historic posting and `whoMayApply` is always null.
- Postings can list several duty locations (one Navy posting lists 194), hiring paths and job series, so each gets a bridge table.
- Salaries are yearly or hourly; grades come as "02" or "2"; a few pay-band numbers are GS grades entered under the wrong plan.
- The 2025 federal hiring freeze is visible: company postings fell from about 4,750 in 2024 to 1,840 in 2025.

## Running it

Prerequisites: [uv](https://docs.astral.sh/uv/), the [Google Cloud CLI](https://cloud.google.com/sdk/docs/install), and a Google Cloud project with BigQuery and billing enabled.

```bash
gcloud auth application-default login          # no key files; dbt and the loader use these credentials
export GCP_PROJECT_ID=your-project-id
uv sync

# Load postings (incremental; first run backfills from 2017, about 1.5 hours)
uv run python -m ingestion.load_usajobs

# Build and test everything in dbt
cd transform
uv run dbt build
uv run dbt docs generate && uv run dbt docs serve   # model docs and lineage graph
```

Python tests and linting: `uv run pytest` and `uv run ruff check .`

## Layout

```
ingestion/            Python loader: API client, BigQuery raw layer, CLI
tests/                Python unit tests
transform/            dbt project (dbt Core 1.12, BigQuery)
  models/staging/     typed, deduplicated postings and bridge tables
  models/intermediate/ company requisitions with mappings applied
  seeds/mappings/     mapping tables (CSV)
  analyses/           pay band equivalence analysis
  tests/              custom data tests
```

## Data source

Job posting data comes from the USAJOBS Historic JOA API at data.usajobs.gov, a public U.S. government data service. This project is not affiliated with or endorsed by USAJOBS, the Office of Personnel Management or the Department of the Navy.
