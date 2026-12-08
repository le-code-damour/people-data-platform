-- One row per posting per duty location. The first listed is the primary.

with latest_versions as (

    select * from {{ ref('base_usajobs__postings_latest') }}

)

select
    concat(cast(control_number as string), '-', cast(location_offset + 1 as string))
        as posting_location_id,
    control_number as usajobs_control_number,
    location_offset + 1 as location_sequence,
    location_offset = 0 as is_primary_location,
    nullif(trim(json_value(location, '$.positionLocationCity')), '') as city,
    nullif(trim(json_value(location, '$.positionLocationState')), '') as state,
    nullif(trim(json_value(location, '$.positionLocationCountry')), '') as country
from latest_versions,
    unnest(json_query_array(record, '$.positionlocations')) as location
        with offset as location_offset
