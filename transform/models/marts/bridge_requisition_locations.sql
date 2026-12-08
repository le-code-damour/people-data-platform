-- One row per requisition per duty location, for postings with several
-- locations (the fact table carries only the primary one).

select
    locations.usajobs_control_number as requisition_id,
    {{ location_key('locations.city', 'locations.state', 'locations.country') }}
        as location_key,
    locations.location_sequence,
    locations.is_primary_location
from {{ ref('stg_usajobs__posting_locations') }} as locations
inner join {{ ref('int_postings__mapped') }} as requisitions
    using (usajobs_control_number)
