-- Every job series on a company posting must have a row in the job architecture
-- seed, so no posting silently loses its job function and family.
select distinct series.job_series_code
from {{ ref('stg_usajobs__posting_job_series') }} as series
inner join {{ ref('stg_usajobs__postings') }} as postings using (usajobs_control_number)
inner join {{ ref('map_agency_business_unit') }} as company
    on postings.hiring_agency_code = company.agency_code
left join {{ ref('map_series_job_architecture') }} as architecture
    on series.job_series_code = architecture.series_code
where architecture.series_code is null
