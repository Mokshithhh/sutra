-- Bronze: raw shipments exactly as landed (plus load metadata).
select *, current_timestamp as _loaded_at
from {{ read_raw('shipments', 'procurement/shipments.parquet', 'parquet') }}
