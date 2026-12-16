select
    shipment_id, po_id, supplier_id, warehouse_id, sku_id,
    cast(dispatch_date as date) as dispatch_date,
    cast(promised_date as date) as promised_date,
    cast(actual_arrival_date as date) as actual_arrival_date,
    cast(qty_shipped as double) as qty_shipped,
    cast(qty_received as double) as qty_received
from {{ ref('bronze_shipments') }}
qualify row_number() over (partition by shipment_id order by dispatch_date) = 1
