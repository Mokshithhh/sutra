# What-if scenarios

As of 2025-10-12; 7-day day-by-day simulation, 40 demand/lateness samples (common random numbers across policies). BAU = reorder-point replenishment on trailing sales. Sutra = forecast-driven replenishment + approved exception actions. Demand is drawn around the generator's true expected demand. Cost = lost margin + goodwill on stockouts + written-off perishables + action costs (trips, handling, markdown discount, expedite premium).

**Baseline (no shock):** reorder-point fill rate 88.8%, cost ₹78.4 lakh; Sutra 91.2% (forecast-driven replenishment alone: 91.2%), cost ₹66.0 lakh, saving ₹12.4 lakh (P10-P90 ₹10.7 lakh to ₹14.0 lakh).

| Scenario | Fill BAU | Fill Sutra | Shock cost (BAU) | Shock cost (Sutra) | Absorbed | Saving vs BAU |
|---|---:|---:|---:|---:|---:|---:|
| Diwali demand 20% above forecast (sweets, dry fruits, dairy) | 85.0% | 89.0% | ₹29.1 lakh | ₹21.0 lakh | 28% | ₹20.5 lakh |
| Deccan Dairy & Sweets ships every open PO 3 days late | 87.5% | 88.7% | ₹8.9 lakh | ₹18.9 lakh | -111% | ₹2.5 lakh |
| Mumbai heatwave: beverages and ice cream +40%, dairy +15% | 88.3% | 91.0% | ₹2.8 lakh | ₹1.8 lakh | 36% | ₹13.5 lakh |
| WH-WEST cold room failure: 50% of chilled warehouse stock lost | 88.7% | 91.2% | ₹29,749 | ₹27,611 | 7% | ₹12.5 lakh |
| DS-DEL-01 closed for 2 days (local flooding); 70% of orders shift to nearby stores | 88.7% | 91.2% | ₹71,981 | ₹59,643 | 17% | ₹12.6 lakh |
| Diwali surge +20% and Deccan 3 days late | 83.6% | 85.9% | ₹38.3 lakh | ₹45.4 lakh | -18% | ₹5.3 lakh |

Shock cost = scenario cost - baseline cost under the same policy. Absorbed = share of the reorder-point shock cost that Sutra avoids. Saving = BAU cost - Sutra cost on the same samples, net of Sutra's action costs.

A negative 'Absorbed' means the shock costs Sutra more than it costs the reorder-point policy, even though Sutra still ends cheaper overall. This happens with supplier delays: Sutra's baseline sells more of the affected SKUs, so it has more sales to lose when stock does not arrive, and replenishment cannot create stock the warehouse does not have - only expediting can.

- Diwali demand 20% above forecast (sweets, dry fruits, dairy): over 7 days the shock adds ₹29.1 lakh of cost under the reorder-point policy (fill rate 88.8% -> 85.0%), but only ₹21.0 lakh with Sutra (fill rate 89.0%, 7 approved actions), absorbing 28% of it. Total saving vs the reorder-point policy: ₹20.5 lakh.
- Deccan Dairy & Sweets ships every open PO 3 days late: over 7 days the shock adds ₹8.9 lakh of cost under the reorder-point policy (fill rate 88.8% -> 87.5%), but only ₹18.9 lakh with Sutra (fill rate 88.7%, 22 approved actions), absorbing -111% of it. Total saving vs the reorder-point policy: ₹2.5 lakh.
- Mumbai heatwave: beverages and ice cream +40%, dairy +15%: over 7 days the shock adds ₹2.8 lakh of cost under the reorder-point policy (fill rate 88.8% -> 88.3%), but only ₹1.8 lakh with Sutra (fill rate 91.0%, 8 approved actions), absorbing 36% of it. Total saving vs the reorder-point policy: ₹13.5 lakh.
- WH-WEST cold room failure: 50% of chilled warehouse stock lost: over 7 days the shock adds ₹29,749 of cost under the reorder-point policy (fill rate 88.8% -> 88.7%), but only ₹27,611 with Sutra (fill rate 91.2%, 6 approved actions), absorbing 7% of it. Total saving vs the reorder-point policy: ₹12.5 lakh.
- DS-DEL-01 closed for 2 days (local flooding); 70% of orders shift to nearby stores: over 7 days the shock adds ₹71,981 of cost under the reorder-point policy (fill rate 88.8% -> 88.7%), but only ₹59,643 with Sutra (fill rate 91.2%, 12 approved actions), absorbing 17% of it. Total saving vs the reorder-point policy: ₹12.6 lakh.
- Diwali surge +20% and Deccan 3 days late: over 7 days the shock adds ₹38.3 lakh of cost under the reorder-point policy (fill rate 88.8% -> 83.6%), but only ₹45.4 lakh with Sutra (fill rate 85.9%, 28 approved actions), absorbing -18% of it. Total saving vs the reorder-point policy: ₹5.3 lakh.
