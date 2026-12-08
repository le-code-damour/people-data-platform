-- Each bridge must hold exactly as many rows per posting as the posting lists,
-- so unnesting never drops or duplicates values.
with postings as (
    select usajobs_control_number, location_count,
           array_length(hiring_paths) as hiring_path_count,
           array_length(job_series_codes) as job_series_count
    from {{ ref('stg_usajobs__postings') }}
),
locations as (
    select usajobs_control_number, count(*) as n
    from {{ ref('stg_usajobs__posting_locations') }} group by 1
),
paths as (
    select usajobs_control_number, count(*) as n
    from {{ ref('stg_usajobs__posting_hiring_paths') }} group by 1
),
series as (
    select usajobs_control_number, count(*) as n
    from {{ ref('stg_usajobs__posting_job_series') }} group by 1
)
select postings.*
from postings
left join locations using (usajobs_control_number)
left join paths using (usajobs_control_number)
left join series using (usajobs_control_number)
where coalesce(locations.n, 0) != coalesce(postings.location_count, 0)
   or coalesce(paths.n, 0) != coalesce(postings.hiring_path_count, 0)
   or coalesce(series.n, 0) != coalesce(postings.job_series_count, 0)
