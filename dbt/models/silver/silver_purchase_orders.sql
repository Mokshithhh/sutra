select
    po_id, cast(order_date as date) as order_date, supplier_id, warehouse_id, sku_id,
    cast(qty_ordered as double) as qty_ordered, cast(unit_cost_inr as double) as unit_cost_inr,
    cast(promised_date as date) as promised_date, status
from {{ ref('bronze_purchase_orders') }}
qualify row_number() over (partition by po_id order by order_date) = 1
