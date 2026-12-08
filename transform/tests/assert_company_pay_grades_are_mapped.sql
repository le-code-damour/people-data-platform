-- Every pay plan and grade (minimum and maximum) on a company posting must have a
-- GS-equivalent row, so no posting falls out of the level mapping.
with company_grades as (
    select distinct postings.pay_plan, safe_cast(grade as int64) as grade
    from {{ ref('stg_usajobs__postings') }} as postings
    inner join {{ ref('map_agency_business_unit') }} as company
        on postings.hiring_agency_code = company.agency_code,
        unnest([postings.minimum_grade, postings.maximum_grade]) as grade
)
select company_grades.*
from company_grades
left join {{ ref('map_pay_plan_grade_equivalence') }} as equivalence
    using (pay_plan, grade)
where equivalence.pay_plan is null
