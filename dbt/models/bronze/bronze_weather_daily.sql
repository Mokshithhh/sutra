-- Bronze: raw weather_daily exactly as landed (plus load metadata).
select *, current_timestamp as _loaded_at
from {{ read_raw('weather_daily', 'reference/weather_daily.csv', 'csv') }}
