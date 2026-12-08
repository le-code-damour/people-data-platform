-- A posting can't close before it opens.
select usajobs_control_number, position_open_date, position_close_date
from {{ ref('stg_usajobs__postings') }}
where position_close_date < position_open_date
