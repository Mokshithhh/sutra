select k.*, s.supplier_name, s.base_lead_time_days,
       k.unit_price_inr - k.unit_cost_inr as unit_margin_inr
from {{ ref('silver_skus') }} k
left join {{ ref('silver_suppliers') }} s using (supplier_id)
