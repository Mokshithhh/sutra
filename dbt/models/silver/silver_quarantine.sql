-- Rejected rows with reason codes. DUPLICATE rows are auto-fixed (dropped); the rest are held for review.
select
    'orders' as source_table,
    order_line_id as record_key,
    reject_reason as reason_code,
    case when reject_reason = 'DUPLICATE' then 'dropped_duplicate' else 'quarantined' end as dq_action,
    _batch_id as batch_id,
    cast(_ingested_at as timestamp) as ingested_at,
    cast(order_date as varchar) as business_date,
    cast(store_id as varchar) as store_id,
    cast(sku_id as varchar) as sku_id,
    cast(quantity as double) as raw_quantity,
    cast(unit as varchar) as raw_unit
from {{ ref('int_orders_checked') }}
where reject_reason is not null
union all
select
    'inventory_snapshots',
    cast(snapshot_date as varchar) || '|' || location_id || '|' || sku_id,
    reject_reason,
    case when reject_reason = 'DUPLICATE' then 'dropped_duplicate' else 'quarantined' end,
    _batch_id,
    cast(_ingested_at as timestamp),
    cast(snapshot_date as varchar),
    location_id,
    sku_id,
    cast(on_hand_qty as double),
    null
from {{ ref('int_inventory_checked') }}
where reject_reason is not null
