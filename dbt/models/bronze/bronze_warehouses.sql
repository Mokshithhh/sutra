-- Bronze: raw warehouses exactly as landed (plus load metadata).
select *, current_timestamp as _loaded_at
from {{ read_raw('warehouses', 'master/warehouses.csv', 'csv') }}
