with src as (
    select
        *,
        row_number() over (
            partition by snapshot_date, location_id, sku_id order by _ingested_at, _batch_id
        ) as _dup_rank
    from {{ ref('bronze_inventory_snapshots') }}
),
locs as (
    select store_id as location_id from {{ ref('silver_stores') }}
    union all
    select warehouse_id from {{ ref('silver_warehouses') }}
)
select
    s.*,
    case
        when s._dup_rank > 1 then 'DUPLICATE'
        when s.location_id is null then 'NULL_LOCATION'
        when l.location_id is null then 'UNKNOWN_LOCATION'
        when k.sku_id is null then 'UNKNOWN_SKU'
        when s.on_hand_qty < 0 then 'NEGATIVE_ON_HAND'
        when cast(s.snapshot_date as date) > cast(s._ingested_at as date) then 'FUTURE_DATE'
    end as reject_reason
from src s
left join locs l on s.location_id = l.location_id
left join {{ ref('silver_skus') }} k on s.sku_id = k.sku_id
