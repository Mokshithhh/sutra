-- Every bronze order row with standardised units and DQ reason codes (priority order).
-- If the DQ agent has run (dq.dq_issue_log exists), its decisions are applied on top of the SQL
-- rules: it also catches re-keyed duplicates and "silent" gram quantities labelled as kg.
{%- set dq_log = adapter.get_relation(database=target.database, schema='dq', identifier='dq_issue_log') %}
with agent as (
    {%- if dq_log is not none and var('use_dq_agent', true) %}
    select record_key as order_line_id,
           bool_or(issue_type = 'duplicate_order' and detail = 'rekeyed') as agent_rekeyed,
           bool_or(issue_type = 'unit_mismatch') as agent_unit_mismatch,
           max(case when action = 'quarantined' then upper(issue_type) end) as agent_quarantine
    from {{ dq_log }}
    where "table" = 'orders'
    group by 1
    {%- else %}
    select null::varchar as order_line_id, false as agent_rekeyed, false as agent_unit_mismatch,
           null::varchar as agent_quarantine
    where false
    {%- endif %}
),
src_raw as (
    select
        *,
        row_number() over (partition by order_line_id order by _ingested_at, _batch_id) as _dup_rank
    from {{ ref('bronze_orders') }}
),
src as (
    select r.*,
           coalesce(a.agent_rekeyed, false) as agent_rekeyed_dup,
           coalesce(a.agent_unit_mismatch, false) as agent_unit_mismatch,
           a.agent_quarantine
    from src_raw r
    left join agent a using (order_line_id)
),
std as (
    select
        s.*,
        lower(trim(s.unit)) in ('g', 'gm', 'gms', 'gram', 'grams') or s.agent_unit_mismatch as is_gram_unit,
        case when lower(trim(s.unit)) in ('g', 'gm', 'gms', 'gram', 'grams') or s.agent_unit_mismatch then s.quantity / 1000.0
             else s.quantity end as quantity_std,
        case when lower(trim(s.unit)) in ('g', 'gm', 'gms', 'gram', 'grams') or s.agent_unit_mismatch then 'kg'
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
        when _dup_rank > 1 or agent_rekeyed_dup then 'DUPLICATE'
        when store_id is null then 'NULL_STORE_ID'
        when not store_known then 'UNKNOWN_STORE'
        when not sku_known then 'UNKNOWN_SKU'
        when quantity is null or quantity <= 0 then 'NEGATIVE_QUANTITY'
        when cast(order_date as date) > cast(_ingested_at as date) then 'FUTURE_DATE'
        when unit_std not in ('kg', 'unit') then 'INVALID_UNIT'
        when unit_std <> sku_uom then 'UOM_MISMATCH'
        when agent_quarantine is not null then 'AGENT_' || agent_quarantine
    end as reject_reason,
    is_gram_unit as was_unit_converted,
    ingest_lag_days > {{ var('late_arrival_days') }} as is_late_arriving
from std
