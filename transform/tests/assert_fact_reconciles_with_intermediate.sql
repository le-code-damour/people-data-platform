-- The requisition fact must hold every company requisition exactly once, and
-- its openings must add up to the intermediate model's.
with intermediate as (
    select count(*) as requisitions, sum(openings_to_fill) as openings
    from {{ ref('int_postings__mapped') }}
),
fact as (
    select count(*) as requisitions, sum(openings_to_fill) as openings
    from {{ ref('fct_requisitions') }}
)
select intermediate.*, fact.requisitions as fact_requisitions, fact.openings as fact_openings
from intermediate cross join fact
where intermediate.requisitions != fact.requisitions
   or intermediate.openings != fact.openings
