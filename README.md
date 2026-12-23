# people-data-platform

[![CI](https://github.com/le-code-damour/people-data-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/le-code-damour/people-data-platform/actions/workflows/ci.yml)

An end-to-end people data pipeline on BigQuery and dbt. Real federal job postings become the requisitions of a fictional company; a synthetic workforce (in progress) will be generated on top, so recruiting and workforce metrics can be modeled, tested and checked against known answers.

**Write-up:** [chrisdamour.com/data-engineering](https://chrisdamour.com/data-engineering/) covers what v1 does, the decisions behind it and what the data showed.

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
dbt marts              requisition fact, dimensions and a location bridge (star schema)
```

## Model lineage

Generated from the dbt project by `scripts/generate_readme_diagrams.py`; CI fails if it's out of date. Cylinders are raw BigQuery tables; arrows point from each input to the model that uses it.

<!-- lineage:start -->
```mermaid
flowchart LR
  subgraph source["Raw (BigQuery)"]
    src_usajobs_historicjoa_postings[("raw_usajobs.historicjoa_postings")]
    src_usajobs_load_log[("raw_usajobs.load_log")]
  end
  subgraph seed["Mapping seeds"]
    map_agency_business_unit["map_agency_business_unit"]
    map_clearance_level["map_clearance_level"]
    map_grade_corrections["map_grade_corrections"]
    map_hiring_path_audience["map_hiring_path_audience"]
    map_level["map_level"]
    map_openings_text["map_openings_text"]
    map_pay_plan_grade_equivalence["map_pay_plan_grade_equivalence"]
    map_requisition_status["map_requisition_status"]
    map_series_job_architecture["map_series_job_architecture"]
    map_state_region["map_state_region"]
  end
  subgraph staging["Staging"]
    base_usajobs__postings_latest["base_usajobs__postings_latest (ephemeral)"]
    stg_usajobs__posting_hiring_paths["stg_usajobs__posting_hiring_paths"]
    stg_usajobs__posting_job_series["stg_usajobs__posting_job_series"]
    stg_usajobs__posting_locations["stg_usajobs__posting_locations"]
    stg_usajobs__postings["stg_usajobs__postings"]
  end
  subgraph intermediate["Intermediate"]
    int_postings__mapped["int_postings__mapped"]
  end
  subgraph marts["Marts"]
    bridge_requisition_locations["bridge_requisition_locations"]
    dim_business_unit["dim_business_unit"]
    dim_date["dim_date"]
    dim_job_series["dim_job_series"]
    dim_level["dim_level"]
    dim_location["dim_location"]
    dim_requisition["dim_requisition"]
    fct_requisitions["fct_requisitions"]
  end
  base_usajobs__postings_latest --> stg_usajobs__posting_hiring_paths
  base_usajobs__postings_latest --> stg_usajobs__posting_job_series
  base_usajobs__postings_latest --> stg_usajobs__posting_locations
  base_usajobs__postings_latest --> stg_usajobs__postings
  int_postings__mapped --> bridge_requisition_locations
  int_postings__mapped --> dim_location
  int_postings__mapped --> dim_requisition
  int_postings__mapped --> fct_requisitions
  stg_usajobs__posting_hiring_paths --> int_postings__mapped
  stg_usajobs__posting_job_series --> int_postings__mapped
  stg_usajobs__posting_locations --> bridge_requisition_locations
  stg_usajobs__posting_locations --> dim_location
  stg_usajobs__posting_locations --> int_postings__mapped
  stg_usajobs__postings --> int_postings__mapped
  map_agency_business_unit --> dim_business_unit
  map_agency_business_unit --> int_postings__mapped
  map_clearance_level --> int_postings__mapped
  map_grade_corrections --> int_postings__mapped
  map_hiring_path_audience --> int_postings__mapped
  map_level --> dim_level
  map_level --> int_postings__mapped
  map_openings_text --> int_postings__mapped
  map_pay_plan_grade_equivalence --> int_postings__mapped
  map_requisition_status --> int_postings__mapped
  map_series_job_architecture --> dim_job_series
  map_series_job_architecture --> int_postings__mapped
  map_state_region --> dim_location
  map_state_region --> int_postings__mapped
  src_usajobs_historicjoa_postings --> base_usajobs__postings_latest
  src_usajobs_load_log --> base_usajobs__postings_latest
```
<!-- lineage:end -->

## Requisition star schema

The marts follow a star schema: one fact table of requisitions with keys to descriptive dimensions. Generated from dbt tests (`unique` marks primary keys, `relationships` draws the lines), so it can't drift from the models.

<!-- erd:start -->
```mermaid
erDiagram
  dim_location ||--o{ bridge_requisition_locations : "location_key"
  dim_requisition ||--o{ bridge_requisition_locations : "requisition_id"
  dim_business_unit ||--o{ fct_requisitions : "business_unit_code"
  dim_job_series ||--o{ fct_requisitions : "job_series_code"
  dim_level ||--o{ fct_requisitions : "level_code"
  dim_date ||--o{ fct_requisitions : "open_date"
  dim_location ||--o{ fct_requisitions : "primary_location_key"
  dim_requisition ||--|| fct_requisitions : "requisition_id"
  bridge_requisition_locations {
    int64 requisition_id FK
    string location_key FK
  }
  dim_business_unit {
    string business_unit_code PK
    string business_unit_name
  }
  dim_date {
    date date_day PK
  }
  dim_job_series {
    string job_series_code PK
    string job_family
    string job_function
  }
  dim_level {
    string level_code PK
    int64 level_number UK
  }
  dim_location {
    string location_key PK
    string region
  }
  dim_requisition {
    int64 requisition_id PK
    string posting_audience
    string clearance_level_name
    string requisition_status
  }
  fct_requisitions {
    int64 requisition_id PK, FK
    string business_unit_code FK
    string job_series_code FK
    string level_code FK
    string primary_location_key FK
    date open_date FK
    date close_date
    int64 openings_to_fill
    int64 days_open
    numeric annual_minimum_salary
    numeric annual_maximum_salary
    boolean is_filled_status
    boolean is_cancelled
    boolean is_outcome_known
  }
```
<!-- erd:end -->

## Status

| Release | Scope | Status |
|---|---|---|
| v1 | Ingestion, raw layer, staging, mapping seeds, requisition models, tests and docs | Built; [write-up](https://chrisdamour.com/data-engineering/) published |
| v2 | Synthetic workforce (ATS and HRIS extracts with planted effects and injected data problems), funnel and workforce metrics, snapshots and incremental models; adds O*NET occupational skills | Designed |
| v3 | Row-level and column-level security; job architecture owned in a Google Sheet and synced with Fivetran | Planned |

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

`dbt build` also runs the dbt unit tests (`uv run dbt test --select test_type:unit` alone). They check model logic against small made-up inputs, such as how blank or "Few" openings are filled in, and they run in BigQuery, so CI (which has no cloud credentials) can't run them.

Python tests, linting and type checking: `uv run pytest`, `uv run ruff check .` and `uv run mypy` (strict; CI runs these, plus `dbt parse` and the lineage diagram check, on every push; no cloud credentials needed).

Regenerate the README diagrams after changing models: `uv run python scripts/generate_readme_diagrams.py`

## Layout

```
ingestion/            Python loader: API client, BigQuery raw layer, CLI
tests/                Python unit tests
scripts/              README diagram generator (lineage and ER)
.github/workflows/    CI checks
transform/            dbt project (dbt Core 1.12, BigQuery)
  models/staging/     typed, deduplicated postings and bridge tables
  models/intermediate/ company requisitions with mappings applied
  models/marts/       requisition star schema (fact, dimensions, bridge)
  seeds/mappings/     mapping tables (CSV)
  analyses/           pay band equivalence analysis
  tests/              custom data tests
```

## Data source

Job posting data comes from the USAJOBS Historic JOA API at data.usajobs.gov, a public U.S. government data service. This project is not affiliated with or endorsed by USAJOBS, the Office of Personnel Management or the Department of the Navy.
