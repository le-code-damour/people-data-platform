-- OPM series codes are four digits; anything else means a parsing problem
-- (e.g., lost leading zeros).
select usajobs_control_number, job_series_code
from {{ ref('stg_usajobs__posting_job_series') }}
where not regexp_contains(job_series_code, r'^[0-9]{4}$')
