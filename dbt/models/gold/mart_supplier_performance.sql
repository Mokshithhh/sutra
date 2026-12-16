-- Supplier x month: OTIF, on-time, in-full and delay statistics (delivered shipments only).
select
    f.supplier_id,
    s.supplier_name,
    strftime(f.promised_date, '%Y-%m') as year_month,
    count(*) as shipments,
    avg(case when f.is_otif then 1.0 else 0.0 end) as otif_rate,
    avg(case when f.is_on_time then 1.0 else 0.0 end) as on_time_rate,
    avg(case when f.is_in_full then 1.0 else 0.0 end) as in_full_rate,
    avg(greatest(f.delay_days, 0)) as avg_delay_days,
    max(f.delay_days) as max_delay_days,
    sum(f.qty_received) / nullif(sum(f.qty_ordered), 0) as quantity_fill_rate
from {{ ref('fct_shipments') }} f
join {{ ref('dim_supplier') }} s using (supplier_id)
where not f.is_in_transit
group by 1, 2, 3
