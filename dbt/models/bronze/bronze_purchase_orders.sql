-- Bronze: raw purchase_orders exactly as landed (plus load metadata).
select *, current_timestamp as _loaded_at
from {{ read_raw('purchase_orders', 'procurement/purchase_orders.parquet', 'parquet') }}
