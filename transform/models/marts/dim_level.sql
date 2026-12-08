-- One row per company level (L1-L10), with the GS-equivalent grades it covers.

with graded_levels as (

    select
        level_code,
        level_number,
        min(gs_equivalent_grade) as gs_equivalent_min,
        max(gs_equivalent_grade) as gs_equivalent_max
    from {{ ref('map_level') }}
    group by 1, 2

),

all_levels as (

    select * from graded_levels
    union all
    -- Executive plans have no grade; they are L10 by rule.
    select 'L10', 10, cast(null as int64), cast(null as int64)

)

select
    level_code,
    level_number,
    gs_equivalent_min,
    gs_equivalent_max,
    case
        when level_number = 10 then 'Executive'
        when gs_equivalent_min = gs_equivalent_max
            then concat('GS-equivalent ', cast(gs_equivalent_min as string))
        else concat(
            'GS-equivalent ', cast(gs_equivalent_min as string), '-',
            cast(gs_equivalent_max as string)
        )
    end as level_description
from all_levels
