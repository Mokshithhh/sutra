-- Every bronze order row with standardised units and DQ reason codes (priority order).
with src as (
    select
        *,
        row_number() over (partition by order_line_id order by _ingested_at, _batch_id) as _dup_rank
    from {{ ref('bronze_orders') }}
),
std as (
    select
        s.*,
        lower(trim(s.unit)) in ('g', 'gm', 'gms', 'gram', 'grams') as is_gram_unit,
        case when lower(trim(s.unit)) in ('g', 'gm', 'gms', 'gram', 'grams') then s.quantity / 1000.0
             else s.quantity end as quantity_std,
        case when lower(trim(s.unit)) in ('g', 'gm', 'gms', 'gram', 'grams') then 'kg'
             else lower(trim(s.unit)) end as unit_std,
        {{ date_diff_days('cast(s.order_date as date)', 'cast(s._ingested_at as date)') }} as ingest_lag_days,
        st.store_id is not null as store_known,
        k.sku_id is not null as sku_known,
        k.uom as sku_uom
    from src s
    left join {{ ref('silver_stores') }} st on trim(s.store_id) = st.store_id
    left join {{ ref('silver_skus') }} k on trim(s.sku_id) = k.sku_id
)
select
    *,
    case
        when _dup_rank > 1 then 'DUPLICATE'
        when store_id is null then 'NULL_STORE_ID'
        when not store_known then 'UNKNOWN_STORE'
        when not sku_known then 'UNKNOWN_SKU'
        when quantity is null or quantity <= 0 then 'NEGATIVE_QUANTITY'
        when cast(order_date as date) > cast(_ingested_at as date) then 'FUTURE_DATE'
        when unit_std not in ('kg', 'unit') then 'INVALID_UNIT'
        when unit_std <> sku_uom then 'UOM_MISMATCH'
    end as reject_reason,
    is_gram_unit as was_unit_converted,
    ingest_lag_days > {{ var('late_arrival_days') }} as is_late_arriving
from std
