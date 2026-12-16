select s.*, w.warehouse_name
from {{ ref('silver_stores') }} s
left join {{ ref('silver_warehouses') }} w using (warehouse_id)
