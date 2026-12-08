-- One row per posting per hiring path (who may apply). Some postings list none.

with latest_versions as (

    select * from {{ ref('base_usajobs__postings_latest') }}

)

select
    concat(cast(control_number as string), '-', cast(path_offset + 1 as string))
        as posting_hiring_path_id,
    control_number as usajobs_control_number,
    path_offset + 1 as hiring_path_sequence,
    trim(json_value(hiring_path, '$.hiringPath')) as hiring_path
from latest_versions,
    unnest(json_query_array(record, '$.hiringpaths')) as hiring_path
        with offset as path_offset
