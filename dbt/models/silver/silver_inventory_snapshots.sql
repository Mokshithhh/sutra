select
    cast(snapshot_date as date) as snapshot_date,
    location_id, location_type, sku_id,
    cast(on_hand_qty as double) as on_hand_qty,
    cast(in_transit_qty as double) as in_transit_qty,
    cast(received_qty as double) as received_qty,
    cast(expired_qty as double) as expired_qty,
    cast(expiring_1d_qty as double) as expiring_1d_qty,
    cast(expiring_2d_qty as double) as expiring_2d_qty,
    cast(expiring_3d_qty as double) as expiring_3d_qty,
    cast(_ingested_at as timestamp) as ingested_at
from {{ ref('int_inventory_checked') }}
where reject_reason is null
