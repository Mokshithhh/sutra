select
    cast(event_date as date) as event_date, event_name, event_type, city,
    cast(intensity as double) as intensity,
    cast(window_start as date) as window_start, cast(window_end as date) as window_end
from {{ ref('bronze_festival_calendar') }}
