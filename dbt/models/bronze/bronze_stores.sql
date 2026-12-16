-- Bronze: raw stores exactly as landed (plus load metadata).
select *, current_timestamp as _loaded_at
from {{ read_raw('stores', 'master/stores.csv', 'csv') }}
