-- Bronze: raw suppliers exactly as landed (plus load metadata).
select *, current_timestamp as _loaded_at
from {{ read_raw('suppliers', 'master/suppliers.csv', 'csv') }}
