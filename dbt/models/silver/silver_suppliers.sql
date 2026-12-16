select trim(supplier_id) as supplier_id, supplier_name, cast(base_lead_time_days as integer) as base_lead_time_days
from {{ ref('bronze_suppliers') }}
