-- Clean, typed, deduplicated order lines. Safe auto-fixes applied: dedupe, g -> kg conversion.
-- Late-arriving rows are accepted into their correct business date and flagged.
select
    order_line_id,
    cast(order_date as date) as order_date,
    trim(store_id) as store_id,
    trim(sku_id) as sku_id,
    cast(quantity_std as double) as quantity,
    unit_std as unit,
    cast(unit_price_inr as double) as unit_price_inr,
    cast(quantity_std * unit_price_inr as double) as gross_value_inr,
    cast(n_customer_orders as integer) as n_customer_orders,
    channel,
    source_system,
    cast(_ingested_at as timestamp) as ingested_at,
    _batch_id as batch_id,
    was_unit_converted,
    is_late_arriving
from {{ ref('int_orders_checked') }}
where reject_reason is null
