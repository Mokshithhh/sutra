-- One row per city x day: weather plus festival context (the India signals used by forecasting).
with spine as (
    select d.date_day, c.city
    from {{ ref('dim_date') }} d
    cross join (select distinct city from {{ ref('silver_stores') }}) c
),
fest as (
    select
        s.date_day, s.city,
        max(f.intensity) as festival_intensity,
        arg_max(f.event_name, f.intensity) as festival_name,
        min({{ date_diff_days('s.date_day', 'f.event_date') }}) filter (where f.event_date >= s.date_day) as days_to_festival
    from spine s
    join {{ ref('silver_festival_calendar') }} f
      on f.city = s.city and f.event_type = 'festival'
     and s.date_day between f.window_start and f.window_end
    group by 1, 2
),
nxt as (
    select s.date_day, s.city, min({{ date_diff_days('s.date_day', 'f.event_date') }}) as days_to_next_festival
    from spine s
    join {{ ref('silver_festival_calendar') }} f
      on f.city = s.city and f.event_type = 'festival' and f.intensity >= 0.5
     and f.event_date >= s.date_day and f.event_date <= s.date_day + interval 60 day
    group by 1, 2
),
hol as (
    select event_date as date_day, city, true as is_regional_holiday
    from {{ ref('silver_festival_calendar') }}
    where event_type = 'regional_holiday'
    group by 1, 2
)
select
    s.date_day, s.city,
    coalesce(fest.festival_intensity, 0) as festival_intensity,
    fest.festival_name,
    fest.festival_name is not null as is_festival_window,
    fest.days_to_festival,
    coalesce(nxt.days_to_next_festival, 61) as days_to_next_festival,
    coalesce(hol.is_regional_holiday, false) as is_regional_holiday,
    w.temp_max_c, w.temp_min_c, w.rainfall_mm, w.humidity_pct,
    coalesce(w.temp_max_c >= 40, false) as is_heatwave,
    coalesce(w.rainfall_mm >= 30, false) as is_heavy_rain
from spine s
left join fest using (date_day, city)
left join nxt using (date_day, city)
left join hol using (date_day, city)
left join {{ ref('silver_weather_daily') }} w on w.weather_date = s.date_day and w.city = s.city
