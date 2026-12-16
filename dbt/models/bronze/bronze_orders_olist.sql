-- Optional extra source (Olist, mapped to the Sutra orders schema). Enable with --vars '{include_olist: true}'.
{{ config(enabled = var('include_olist', false)) }}
select *, current_timestamp as _loaded_at
from {{ read_raw('orders_olist', 'orders_olist/*.parquet', 'parquet') }}
