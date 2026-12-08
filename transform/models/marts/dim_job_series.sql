-- One row per job series in the company's job architecture: series, job family
-- and job function.

select
    series_code as job_series_code,
    series_title,
    occupational_group_code,
    job_function,
    job_family,
    is_trades,
    onet_soc_code
from {{ ref('map_series_job_architecture') }}
