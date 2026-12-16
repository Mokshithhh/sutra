select
    trim(store_id) as store_id, store_name, city, region, trim(warehouse_id) as warehouse_id,
    cast(lat as double) as lat, cast(lon as double) as lon, cast(open_date as date) as open_date,
    cast(capacity_units as integer) as capacity_units,
    cast(chiller_capacity_units as integer) as chiller_capacity_units
from {{ ref('bronze_stores') }}
