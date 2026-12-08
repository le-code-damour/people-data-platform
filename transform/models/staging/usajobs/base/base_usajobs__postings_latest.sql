{{ config(materialized='ephemeral') }}

-- The latest version of each posting from a successful load: the one place
-- this rule lives, shared by the postings model and its bridge models.
-- Rows from failed or partial loads are ignored, even if they landed.

with succeeded_loads as (

    select distinct load_id
    from {{ source('usajobs', 'load_log') }}
    where status = 'succeeded'

)

select raw_postings.*
from {{ source('usajobs', 'historicjoa_postings') }} as raw_postings
inner join succeeded_loads using (load_id)
qualify row_number() over (
    partition by raw_postings.control_number
    order by raw_postings.extracted_at desc, raw_postings.load_id desc
) = 1
