-- One row per posting per OPM occupational series. The first listed is the primary.

with latest_versions as (

    select * from {{ ref('base_usajobs__postings_latest') }}

)

select
    concat(cast(control_number as string), '-', cast(series_offset + 1 as string))
        as posting_job_series_id,
    control_number as usajobs_control_number,
    series_offset + 1 as series_sequence,
    series_offset = 0 as is_primary_series,
    trim(json_value(job_category, '$.series')) as job_series_code
from latest_versions,
    unnest(json_query_array(record, '$.jobcategories')) as job_category
        with offset as series_offset
