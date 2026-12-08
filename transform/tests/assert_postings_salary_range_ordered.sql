-- The bottom of a posted pay range can't be above the top.
select usajobs_control_number, minimum_salary, maximum_salary
from {{ ref('stg_usajobs__postings') }}
where minimum_salary > maximum_salary
