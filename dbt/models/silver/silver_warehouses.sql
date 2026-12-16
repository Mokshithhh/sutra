select trim(warehouse_id) as warehouse_id, warehouse_name, city, cast(capacity_units as integer) as capacity_units
from {{ ref('bronze_warehouses') }}
