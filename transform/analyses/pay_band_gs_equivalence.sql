-- Proposes a GS-equivalent grade range for each non-GS pay plan and band the
-- company uses, by comparing posted salaries with GS postings from the same year.
--
-- Method:
--   1. Use postings with a single grade or band (minimum = maximum), so each
--      salary range belongs to one band. Annualize hourly pay (x 2,087 hours).
--   2. GS reference: median posted minimum and maximum salary per GS grade per
--      year, across all Navy GS postings (pay tables are the same Navy-wide).
--   3. For each company pay plan + band and year, find the GS grade whose median
--      minimum is closest to the band's median minimum (gs_equivalent_min), and
--      likewise for the maximum (gs_equivalent_max).
--   4. Summarize across years: the median match, plus the spread, so unstable
--      matches stand out for review.
-- Output is a proposal. A person reviews it, then the reviewed values go into the
-- map_pay_plan_grade_equivalence seed. This file stays as the evidence.
--
-- Run: dbt compile --select pay_band_gs_equivalence, then run the compiled SQL in
-- target/compiled/ (BigQuery console or bq query).

with postings as (

    select
        postings.usajobs_control_number,
        extract(year from postings.position_open_date) as open_year,
        postings.hiring_agency_code,
        postings.pay_plan,
        safe_cast(postings.minimum_grade as int64) as band,
        case postings.salary_type
            when 'Per Year' then postings.minimum_salary
            when 'Per Hour' then postings.minimum_salary * 2087
        end as annual_minimum_salary,
        case postings.salary_type
            when 'Per Year' then postings.maximum_salary
            when 'Per Hour' then postings.maximum_salary * 2087
        end as annual_maximum_salary
    from {{ ref('stg_usajobs__postings') }} as postings
    where postings.salary_type in ('Per Year', 'Per Hour')
      and postings.minimum_salary > 0
      and safe_cast(postings.minimum_grade as int64) = safe_cast(postings.maximum_grade as int64)

),

gs_reference as (

    select
        open_year,
        band as gs_grade,
        approx_quantiles(annual_minimum_salary, 2)[offset(1)] as median_minimum_salary,
        approx_quantiles(annual_maximum_salary, 2)[offset(1)] as median_maximum_salary,
        count(*) as postings
    from postings
    where pay_plan = 'GS'
    group by 1, 2
    having count(*) >= 20

),

company_bands as (

    select
        postings.pay_plan,
        postings.band,
        postings.open_year,
        approx_quantiles(postings.annual_minimum_salary, 2)[offset(1)] as median_minimum_salary,
        approx_quantiles(postings.annual_maximum_salary, 2)[offset(1)] as median_maximum_salary,
        count(*) as postings
    from postings
    inner join {{ ref('map_agency_business_unit') }} as company
        on postings.hiring_agency_code = company.agency_code
    where postings.pay_plan not in ('GS', 'ES', 'ST', 'SL', 'EE')
      and postings.band is not null
    group by 1, 2, 3
    having count(*) >= 3

),

minimum_matches as (

    select company_bands.*, gs_reference.gs_grade as gs_match_for_minimum
    from company_bands
    inner join gs_reference using (open_year)
    qualify row_number() over (
        partition by company_bands.pay_plan, company_bands.band, company_bands.open_year
        order by abs(gs_reference.median_minimum_salary - company_bands.median_minimum_salary)
    ) = 1

),

yearly_matches as (

    select minimum_matches.*, gs_reference.gs_grade as gs_match_for_maximum
    from minimum_matches
    inner join gs_reference using (open_year)
    qualify row_number() over (
        partition by minimum_matches.pay_plan, minimum_matches.band, minimum_matches.open_year
        order by abs(gs_reference.median_maximum_salary - minimum_matches.median_maximum_salary)
    ) = 1

)

select
    pay_plan,
    band,
    sum(postings) as postings,
    count(*) as years_matched,
    approx_quantiles(gs_match_for_minimum, 2)[offset(1)] as proposed_gs_equivalent_min,
    approx_quantiles(gs_match_for_maximum, 2)[offset(1)] as proposed_gs_equivalent_max,
    min(gs_match_for_minimum) as lowest_yearly_min_match,
    max(gs_match_for_minimum) as highest_yearly_min_match,
    round(approx_quantiles(median_minimum_salary, 2)[offset(1)]) as typical_minimum_salary,
    round(approx_quantiles(median_maximum_salary, 2)[offset(1)]) as typical_maximum_salary
from yearly_matches
group by 1, 2
order by 1, 2
