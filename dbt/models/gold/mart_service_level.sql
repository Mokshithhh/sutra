-- Store x day service levels. Lost demand on stockout days is estimated from the trailing
-- 28-day average of non-stockout days (true demand is unobservable once shelves are empty).
with base as (
    select
        *,
        avg(case when not is_stockout then units_sold end) over (
            partition by store_id, sku_id order by date_day rows between 28 preceding and 1 preceding
        ) as baseline_rate
    from {{ ref('fct_daily_demand') }}
),
est as (
    select *,
        case when is_stockout then greatest(coalesce(baseline_rate, 0) - units_sold, 0) else 0 end as est_lost_units
    from base
)
select
    date_day,
    store_id,
    city,
    count(*) as active_skus,
    sum(case when is_stockout then 1 else 0 end) as stockout_skus,
    avg(case when is_stockout then 1.0 else 0.0 end) as stockout_rate,
    sum(units_sold) as units_sold,
    sum(est_lost_units) as est_lost_units,
    sum(units_sold) / nullif(sum(units_sold) + sum(est_lost_units), 0) as fill_rate,
    sum(revenue_inr) as revenue_inr,
    sum(expired_units) as wastage_units,
    sum(wastage_value_inr) as wastage_value_inr
from est
group by 1, 2, 3
