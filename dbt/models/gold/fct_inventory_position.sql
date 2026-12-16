-- Inventory position with days of cover (vs trailing 7-day sales) for stores and warehouses.
with store_rate as (
    select date_day, store_id as location_id, sku_id,
           avg(units_sold) over (partition by store_id, sku_id order by date_day
                                 rows between 6 preceding and current row) as avg_daily_sales_7d
    from {{ ref('fct_daily_demand') }}
),
wh_rate as (
    select r.date_day, st.warehouse_id as location_id, r.sku_id, sum(r.avg_daily_sales_7d) as avg_daily_sales_7d
    from store_rate r join {{ ref('dim_store') }} st on st.store_id = r.location_id
    group by 1, 2, 3
),
rate as (select * from store_rate union all select * from wh_rate)
select
    i.snapshot_date, i.location_id, i.location_type, i.sku_id, k.category, k.is_perishable,
    i.on_hand_qty, i.in_transit_qty, i.received_qty, i.expired_qty,
    i.expiring_1d_qty, i.expiring_2d_qty, i.expiring_3d_qty,
    r.avg_daily_sales_7d,
    case when r.avg_daily_sales_7d > 0 then i.on_hand_qty / r.avg_daily_sales_7d end as days_of_cover,
    i.on_hand_qty * k.unit_cost_inr as stock_value_inr
from {{ ref('silver_inventory_snapshots') }} i
join {{ ref('dim_sku') }} k on k.sku_id = i.sku_id
left join rate r on r.date_day = i.snapshot_date and r.location_id = i.location_id and r.sku_id = i.sku_id
