-- One row per distinct duty location on company requisitions. Spellings that
-- differ only in case or spacing share one key.

with company_locations as (

    select
        {{ location_key('locations.city', 'locations.state', 'locations.country') }}
            as location_key,
        locations.city,
        locations.state,
        locations.country
    from {{ ref('stg_usajobs__posting_locations') }} as locations
    inner join {{ ref('int_postings__mapped') }} as requisitions
        using (usajobs_control_number)

),

one_spelling_per_key as (

    select
        location_key,
        min(city) as city,
        min(state) as state,
        min(country) as country
    from company_locations
    group by 1

)

select
    one_spelling_per_key.location_key,
    one_spelling_per_key.city,
    one_spelling_per_key.state,
    one_spelling_per_key.country,
    {{ location_region('one_spelling_per_key.state', 'one_spelling_per_key.country', 'regions.region') }}
        as region
from one_spelling_per_key
left join {{ ref('map_state_region') }} as regions
    on one_spelling_per_key.state = regions.state
