-- One row per business unit (the four company commands).

select
    business_unit_code,
    business_unit_name,
    division_name,
    agency_code as source_agency_code
from {{ ref('map_agency_business_unit') }}
