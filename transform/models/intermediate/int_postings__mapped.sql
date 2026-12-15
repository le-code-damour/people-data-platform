-- One row per company requisition (a posting from one of the four company
-- commands), with every mapping applied: business unit, job architecture,
-- level, audience, clearance, openings, outcome, location and annual pay.
-- Raw federal fields are kept next to the mapped ones so every translation
-- can be traced.

with postings as (

    select * from {{ ref('stg_usajobs__postings') }}

),

-- The company filter: only postings from the four commands in the seed.
company_postings as (

    select
        postings.*,
        business_units.business_unit_code,
        business_units.business_unit_name,
        business_units.division_name
    from postings
    inner join {{ ref('map_agency_business_unit') }} as business_units
        on postings.hiring_agency_code = business_units.agency_code

),

-- Job architecture comes from the primary (first listed) series.
primary_series as (

    select
        series.usajobs_control_number,
        series.job_series_code,
        architecture.series_title,
        architecture.job_function,
        architecture.job_family,
        architecture.is_trades
    from {{ ref('stg_usajobs__posting_job_series') }} as series
    inner join {{ ref('map_series_job_architecture') }} as architecture
        on series.job_series_code = architecture.series_code
    where series.is_primary_series

),

-- Open if any hiring path is "The public"; otherwise Restricted. Program flags
-- say which sourcing programs the posting targets.
audience as (

    select
        paths.usajobs_control_number,
        if(logical_or(path_map.path_group = 'public'), 'Open', 'Restricted') as posting_audience,
        logical_or(path_map.program_flag = 'veteran') as has_veteran_program,
        logical_or(path_map.program_flag = 'military_spouse') as has_military_spouse_program,
        logical_or(path_map.program_flag = 'disability') as has_disability_program,
        logical_or(path_map.program_flag = 'early_career') as has_early_career_program
    from {{ ref('stg_usajobs__posting_hiring_paths') }} as paths
    inner join {{ ref('map_hiring_path_audience') }} as path_map
        on paths.hiring_path = path_map.hiring_path
    group by 1

),

primary_location as (

    select
        locations.usajobs_control_number,
        locations.city as primary_city,
        locations.state as primary_state,
        locations.country as primary_country,
        {{ location_key('locations.city', 'locations.state', 'locations.country') }}
            as primary_location_key,
        {{ location_region('locations.state', 'locations.country', 'regions.region') }}
            as primary_region
    from {{ ref('stg_usajobs__posting_locations') }} as locations
    left join {{ ref('map_state_region') }} as regions
        on locations.state = regions.state
    where locations.is_primary_location

),

-- Pay plan + grade -> GS-equivalent range -> company level. The posting's
-- entry level comes from its lowest grade; its ceiling from its highest.
pay_levels as (

    select
        company_postings.usajobs_control_number,
        safe_cast(company_postings.minimum_grade as int64) as grade_min,
        safe_cast(company_postings.maximum_grade as int64) as grade_max,
        bottom.pay_system_family,
        bottom.confidence as pay_equivalence_confidence,
        bottom.gs_equivalent_min,
        top.gs_equivalent_max,
        case
            when bottom.pay_system_family = 'Executive' then 'L10'
            else entry_level.level_code
        end as level_code,
        case
            when top.pay_system_family = 'Executive' then 'L10'
            else ceiling_level.level_code
        end as level_max_code
    from company_postings
    left join {{ ref('map_pay_plan_grade_equivalence') }} as bottom
        on company_postings.pay_plan = bottom.pay_plan
        and safe_cast(company_postings.minimum_grade as int64) = bottom.grade
    left join {{ ref('map_pay_plan_grade_equivalence') }} as top
        on company_postings.pay_plan = top.pay_plan
        and safe_cast(company_postings.maximum_grade as int64) = top.grade
    left join {{ ref('map_level') }} as entry_level
        on bottom.gs_equivalent_min = entry_level.gs_equivalent_grade
    left join {{ ref('map_level') }} as ceiling_level
        on top.gs_equivalent_max = ceiling_level.gs_equivalent_grade

),

final as (

    select
        -- identifiers
        company_postings.usajobs_control_number,
        company_postings.announcement_number,

        -- organization
        company_postings.business_unit_code,
        company_postings.business_unit_name,
        company_postings.division_name,
        company_postings.hiring_agency_code,

        -- job
        company_postings.position_title,
        primary_series.job_series_code,
        primary_series.series_title,
        primary_series.job_function,
        primary_series.job_family,
        primary_series.is_trades,
        array_length(company_postings.job_series_codes) > 1 as has_multiple_series,
        pay_levels.level_code,
        safe_cast(substr(pay_levels.level_code, 2) as int64) as level_number,
        pay_levels.level_max_code,
        company_postings.is_supervisory as is_people_manager,

        -- pay (federal source fields kept for tracing)
        company_postings.pay_plan,
        pay_levels.grade_min,
        pay_levels.grade_max,
        pay_levels.pay_system_family,
        pay_levels.gs_equivalent_min,
        pay_levels.gs_equivalent_max,
        pay_levels.pay_equivalence_confidence,
        company_postings.salary_type,
        case company_postings.salary_type
            when 'Per Year' then company_postings.minimum_salary
            when 'Per Hour' then company_postings.minimum_salary * 2087
        end as annual_minimum_salary,
        case company_postings.salary_type
            when 'Per Year' then company_postings.maximum_salary
            when 'Per Hour' then company_postings.maximum_salary * 2087
        end as annual_maximum_salary,

        -- audience
        coalesce(audience.posting_audience, 'Restricted') as posting_audience,
        coalesce(audience.has_veteran_program, false) as has_veteran_program,
        coalesce(audience.has_military_spouse_program, false) as has_military_spouse_program,
        coalesce(audience.has_disability_program, false) as has_disability_program,
        coalesce(audience.has_early_career_program, false) as has_early_career_program,

        -- clearance
        company_postings.security_clearance,
        coalesce(clearance.clearance_level_name, 'Unknown') as clearance_level_name,
        clearance.clearance_ordinal,

        -- openings: a number, a Few/Many estimate, or imputed as 1 when blank
        company_postings.total_openings_raw,
        coalesce(company_postings.total_openings, openings_text.openings_estimate, 1)
            as openings_to_fill,
        case
            when company_postings.total_openings is not null then 'posted'
            when openings_text.openings_estimate is not null then 'estimated'
            else 'defaulted'
        end as openings_source,
        company_postings.total_openings is null
            and openings_text.openings_estimate is null as is_openings_imputed,

        -- outcome
        company_postings.position_opening_status,
        status.requisition_status,
        status.is_outcome_known,
        status.is_filled,

        -- location
        primary_location.primary_city,
        primary_location.primary_state,
        primary_location.primary_country,
        primary_location.primary_region,
        primary_location.primary_location_key,
        company_postings.location_count,

        -- dates
        company_postings.position_open_date,
        company_postings.position_close_date,
        date_diff(
            company_postings.position_close_date, company_postings.position_open_date, day
        ) as days_open,

        -- lineage
        company_postings._load_id,
        company_postings._extracted_at

    from company_postings
    left join primary_series using (usajobs_control_number)
    left join audience using (usajobs_control_number)
    left join primary_location using (usajobs_control_number)
    left join pay_levels using (usajobs_control_number)
    left join {{ ref('map_clearance_level') }} as clearance
        on company_postings.security_clearance = clearance.security_clearance
    left join {{ ref('map_openings_text') }} as openings_text
        on company_postings.total_openings_category = openings_text.openings_text
    left join {{ ref('map_requisition_status') }} as status
        on company_postings.position_opening_status = status.position_opening_status

)

select * from final
