-- Bronze: raw festival_calendar exactly as landed (plus load metadata).
select *, current_timestamp as _loaded_at
from {{ read_raw('festival_calendar', 'reference/festival_calendar.csv', 'csv') }}
