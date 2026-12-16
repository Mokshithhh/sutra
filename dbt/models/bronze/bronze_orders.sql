-- Bronze: raw orders exactly as landed (plus load metadata).
select *, current_timestamp as _loaded_at
from {{ read_raw('orders', 'orders/*.parquet', 'parquet') }}
