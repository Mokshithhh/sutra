-- Bronze: raw skus exactly as landed (plus load metadata).
select *, current_timestamp as _loaded_at
from {{ read_raw('skus', 'master/skus.csv', 'csv') }}
