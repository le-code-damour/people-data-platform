-- One row per USAJOBS posting: the latest version from a successful load
-- (see base_usajobs__postings_latest),
-- with fields pulled out of the raw JSON, renamed and typed.
-- Light cleaning only (trim, Y/N to boolean, blanks to null). Mapping to
-- business units, job families and levels happens downstream.

with latest_versions as (

    select * from {{ ref('base_usajobs__postings_latest') }}

),

renamed as (

    select
        -- identifiers
        control_number as usajobs_control_number,
        nullif(trim(json_value(record, '$.announcementNumber')), '') as announcement_number,

        -- organization
        json_value(record, '$.hiringDepartmentCode') as hiring_department_code,
        json_value(record, '$.hiringDepartmentName') as hiring_department_name,
        nullif(trim(json_value(record, '$.hiringAgencyCode')), '') as hiring_agency_code,
        nullif(trim(json_value(record, '$.hiringAgencyName')), '') as hiring_agency_name,
        nullif(trim(json_value(record, '$.hiringSubelementName')), '') as hiring_subelement_name,
        safe_cast(json_value(record, '$.agencyLevel') as int64) as agency_level,

        -- job
        trim(json_value(record, '$.positionTitle')) as position_title,
        json_value(record, '$.appointmentType') as appointment_type,
        json_value(record, '$.workSchedule') as work_schedule,
        json_value(record, '$.serviceType') as service_type,
        json_value(record, '$.travelRequirement') as travel_requirement,
        {{ yes_no_to_boolean('$.supervisoryStatus') }} as is_supervisory,
        {{ yes_no_to_boolean('$.teleworkEligible') }} as is_telework_eligible,
        {{ yes_no_to_boolean('$.securityClearanceRequired') }} as is_security_clearance_required,
        nullif(trim(json_value(record, '$.securityClearance')), '') as security_clearance,
        {{ yes_no_to_boolean('$.drugTestRequired') }} as is_drug_test_required,
        {{ yes_no_to_boolean('$.relocationExpensesReimbursed') }} as is_relocation_reimbursed,

        -- pay (grades stay strings: pay plans use codes like "05" and "00")
        json_value(record, '$.payScale') as pay_plan,
        json_value(record, '$.minimumGrade') as minimum_grade,
        json_value(record, '$.maximumGrade') as maximum_grade,
        json_value(record, '$.promotionPotential') as promotion_potential_grade,
        json_value(record, '$.salaryType') as salary_type,
        safe_cast(json_value(record, '$.minimumSalary') as numeric) as minimum_salary,
        safe_cast(json_value(record, '$.maximumSalary') as numeric) as maximum_salary,

        -- openings: numbers as text, "Few"/"Many" in mixed case, or null
        json_value(record, '$.totalOpenings') as total_openings_raw,
        safe_cast(json_value(record, '$.totalOpenings') as int64) as total_openings,
        case
            when lower(trim(json_value(record, '$.totalOpenings'))) in ('few', 'many')
                then lower(trim(json_value(record, '$.totalOpenings')))
        end as total_openings_category,

        -- dates and status
        position_open_date,
        safe_cast(json_value(record, '$.positionCloseDate') as date) as position_close_date,
        safe_cast(json_value(record, '$.positionExpireDate') as date) as position_expire_date,
        json_value(record, '$.announcementClosingTypeDescription') as announcement_closing_type,
        json_value(record, '$.positionOpeningStatus') as position_opening_status,

        -- application
        json_value(record, '$.whoMayApply') as who_may_apply,
        json_value(record, '$.vendor') as application_vendor,
        -- the source field name is misspelled ("Appy")
        {{ yes_no_to_boolean('$.disableAppyOnline') }} as is_online_apply_disabled,

        -- repeated fields, kept as arrays for convenience; the bridge models
        -- (stg_usajobs__posting_*) hold one row per value
        array(
            select json_value(hiring_path, '$.hiringPath')
            from unnest(json_query_array(record, '$.hiringpaths')) as hiring_path
        ) as hiring_paths,
        array(
            select json_value(job_category, '$.series')
            from unnest(json_query_array(record, '$.jobcategories')) as job_category
        ) as job_series_codes,
        array_length(json_query_array(record, '$.positionlocations')) as location_count,

        -- lineage
        load_id as _load_id,
        extracted_at as _extracted_at

    from latest_versions

)

select * from renamed
