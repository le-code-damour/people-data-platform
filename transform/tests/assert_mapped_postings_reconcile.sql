-- The intermediate model must hold exactly the company's staging postings:
-- joins must not drop or duplicate requisitions.
with expected as (
    select count(*) as postings
    from {{ ref('stg_usajobs__postings') }} as postings
    inner join {{ ref('map_agency_business_unit') }} as company
        on postings.hiring_agency_code = company.agency_code
),
actual as (
    select count(*) as postings from {{ ref('int_postings__mapped') }}
)
select expected.postings as expected_postings, actual.postings as actual_postings
from expected cross join actual
where expected.postings != actual.postings
