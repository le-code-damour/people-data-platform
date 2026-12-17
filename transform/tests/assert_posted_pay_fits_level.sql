-- A posting's annual minimum pay must be within 0.35x-2.5x the median annual
-- minimum of postings at the same entry level opened the same year. A failure
-- usually means a mis-entered grade (add it to map_grade_corrections) or a
-- pay figure in the wrong unit.
with priced as (
    select
        usajobs_control_number,
        level_number,
        extract(year from position_open_date) as open_year,
        annual_minimum_salary
    from {{ ref('int_postings__mapped') }}
    where annual_minimum_salary is not null
),
typical as (
    select
        level_number,
        open_year,
        approx_quantiles(annual_minimum_salary, 2)[offset(1)] as median_minimum_salary
    from priced
    group by 1, 2
)
select
    priced.*,
    typical.median_minimum_salary,
    round(priced.annual_minimum_salary / typical.median_minimum_salary, 2) as ratio_to_median
from priced
inner join typical using (level_number, open_year)
where priced.annual_minimum_salary > 2.5 * typical.median_minimum_salary
   or priced.annual_minimum_salary < 0.35 * typical.median_minimum_salary
