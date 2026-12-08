-- One row per calendar day, 2017 through 2027.

select
    date_day,
    extract(year from date_day) as year,
    extract(quarter from date_day) as quarter,
    extract(month from date_day) as month,
    format_date('%B', date_day) as month_name,
    format_date('%Y-%m', date_day) as year_month,
    date_trunc(date_day, month) as month_start_date,
    date_trunc(date_day, week(monday)) as week_start_date,
    format_date('%A', date_day) as day_name,
    extract(dayofweek from date_day) in (1, 7) as is_weekend
from unnest(generate_date_array('2017-01-01', '2027-12-31')) as date_day
