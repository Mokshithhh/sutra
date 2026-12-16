select
    trim(sku_id) as sku_id, sku_name, category, lower(uom) as uom, pack_size, storage_type,
    cast(shelf_life_days as integer) as shelf_life_days,
    cast(is_perishable as boolean) as is_perishable,
    cast(unit_price_inr as double) as unit_price_inr,
    cast(unit_cost_inr as double) as unit_cost_inr,
    cast(case_pack as integer) as case_pack,
    trim(supplier_id) as supplier_id,
    nullif(festival_tag, '') as festival_tag
from {{ ref('bronze_skus') }}
