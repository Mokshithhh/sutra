-- Bronze: raw inventory_snapshots exactly as landed (plus load metadata).
select *, current_timestamp as _loaded_at
from {{ read_raw('inventory_snapshots', 'inventory_snapshots/*.parquet', 'parquet') }}
