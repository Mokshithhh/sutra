select
    sh.*,
    po.order_date as po_date,
    po.qty_ordered,
    po.unit_cost_inr,
    sh.actual_arrival_date is null as is_in_transit,
    {{ date_diff_days('sh.promised_date', 'sh.actual_arrival_date') }} as delay_days,
    sh.actual_arrival_date <= sh.promised_date as is_on_time,
    sh.qty_received >= 0.98 * po.qty_ordered as is_in_full,
    (sh.actual_arrival_date <= sh.promised_date) and (sh.qty_received >= 0.98 * po.qty_ordered) as is_otif
from {{ ref('silver_shipments') }} sh
join {{ ref('silver_purchase_orders') }} po using (po_id)
