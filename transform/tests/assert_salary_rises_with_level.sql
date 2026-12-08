-- Median posted minimum salary must rise with every level. A failure means a
-- pay-band equivalence put postings at the wrong level.
with by_level as (
    select
        level_number,
        approx_quantiles(annual_minimum_salary, 2)[offset(1)] as median_minimum_salary
    from {{ ref('int_postings__mapped') }}
    where annual_minimum_salary > 0
    group by 1
),
compared as (
    select
        level_number,
        median_minimum_salary,
        lag(median_minimum_salary) over (order by level_number) as previous_level_salary
    from by_level
)
select *
from compared
where median_minimum_salary <= previous_level_salary
