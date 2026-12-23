{{
    config(
        partition_by={'field': 'open_date', 'data_type': 'date', 'granularity': 'month'},
        cluster_by=['business_unit_code', 'job_series_code']
    )
}}

-- One row per company requisition, with keys to every dimension and the
-- measures reports add up: openings, days open, posted pay and outcomes.
-- Partitioned by open month and clustered by business unit and job series, so
-- typical filters (a date range, one business unit) scan less data.

select
    usajobs_control_number as requisition_id,

    -- dimension keys
    business_unit_code,
    job_series_code,
    level_code,
    primary_location_key,
    position_open_date as open_date,
    position_close_date as close_date,

    -- measures
    openings_to_fill,
    days_open,
    annual_minimum_salary,
    annual_maximum_salary,

    -- outcome flags, for counting filled and cancelled requisitions
    requisition_status = 'Filled' as is_filled_status,
    requisition_status = 'Cancelled' as is_cancelled,
    is_outcome_known,
    is_openings_imputed
from {{ ref('int_postings__mapped') }}
