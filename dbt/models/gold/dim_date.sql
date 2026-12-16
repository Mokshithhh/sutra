with bounds as (
    select min(snapshot_date) as d0, max(snapshot_date) + interval 30 day as d1
    from {{ ref('silver_inventory_snapshots') }}
),
spine as (
    select cast(unnest(generate_series(d0, d1, interval 1 day)) as date) as date_day from bounds
)
select
    date_day,
    extract(year from date_day) as year,
    extract(month from date_day) as month,
    extract(day from date_day) as day_of_month,
    extract(isodow from date_day) as iso_day_of_week,
    extract(isodow from date_day) in (6, 7) as is_weekend,
    extract(day from date_day) <= 5 as is_salary_window,
    strftime(date_day, '%Y-%m') as year_month
from spine
