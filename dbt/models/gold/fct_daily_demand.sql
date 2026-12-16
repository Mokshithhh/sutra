-- SKU x dark store x day, zero-filled over every active store-SKU pair (rows exist even with no sales).
-- Sales are censored by stock: is_stockout marks days ending with zero on hand.
with pairs as (
    select distinct location_id as store_id, sku_id
    from {{ ref('silver_inventory_snapshots') }}
    where location_type = 'dark_store'
),
days as (
    select date_day from {{ ref('dim_date') }}
    where date_day <= (select max(snapshot_date) from {{ ref('silver_inventory_snapshots') }})
),
sales as (
    select order_date, store_id, sku_id,
           sum(quantity) as units_sold, sum(gross_value_inr) as revenue_inr,
           sum(n_customer_orders) as n_customer_orders
    from {{ ref('silver_orders') }}
    group by 1, 2, 3
)
select
    d.date_day,
    p.store_id,
    st.city,
    p.sku_id,
    k.category,
    k.is_perishable,
    coalesce(s.units_sold, 0) as units_sold,
    coalesce(s.revenue_inr, 0) as revenue_inr,
    coalesce(s.n_customer_orders, 0) as n_customer_orders,
    i.on_hand_qty as on_hand_eod,
    i.received_qty,
    coalesce(i.expired_qty, 0) as expired_units,
    coalesce(i.expired_qty, 0) * k.unit_cost_inr as wastage_value_inr,
    coalesce(i.on_hand_qty <= 0, false) as is_stockout,
    i.on_hand_qty is null as is_inventory_missing
from days d
cross join pairs p
left join sales s on s.order_date = d.date_day and s.store_id = p.store_id and s.sku_id = p.sku_id
left join {{ ref('silver_inventory_snapshots') }} i
  on i.snapshot_date = d.date_day and i.location_id = p.store_id and i.sku_id = p.sku_id
join {{ ref('dim_store') }} st on st.store_id = p.store_id
join {{ ref('dim_sku') }} k on k.sku_id = p.sku_id
