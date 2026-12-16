select
    cast(date as date) as weather_date, city,
    cast(temp_max_c as double) as temp_max_c, cast(temp_min_c as double) as temp_min_c,
    cast(rainfall_mm as double) as rainfall_mm, cast(humidity_pct as double) as humidity_pct
from {{ ref('bronze_weather_daily') }}
qualify row_number() over (partition by cast(date as date), city order by date) = 1
