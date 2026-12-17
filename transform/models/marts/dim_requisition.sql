-- One row per company requisition: its descriptive attributes. The v2 synthetic
-- application and hire facts join here.

select
    usajobs_control_number as requisition_id,
    usajobs_control_number,
    announcement_number,
    position_title,

    posting_audience,
    has_veteran_program,
    has_military_spouse_program,
    has_disability_program,
    has_early_career_program,

    clearance_level_name,
    clearance_ordinal,
    is_people_manager,
    has_multiple_series,
    location_count,

    requisition_status,
    is_outcome_known,
    is_openings_imputed,
    openings_source,

    level_max_code,
    pay_plan,
    grade_min,
    grade_max,
    is_grade_corrected,
    pay_system_family,
    gs_equivalent_min,
    gs_equivalent_max,
    pay_equivalence_confidence,
    salary_type,

    position_open_date,
    position_close_date
from {{ ref('int_postings__mapped') }}
