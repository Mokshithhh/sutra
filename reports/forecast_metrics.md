# Forecast backtest (synthetic data)

Rolling-origin backtest over 2025: 6 origins, each refit on all prior data, forecasting at a
14-day lead (all demand-history features are >= 14 days old). Weather inputs carry simulated
forecast error. Stockout days (censored sales) are excluded from scoring. All numbers in %.

## Headline

- **Festival windows, planning level (store x category x day):** WAPE 15.19% (A, no India signals) -> **12.44%** (B) = **18.1% lower error**.
- **Festival bias:** A under-forecasts by -6.56% (drives stockouts); B by -1.78%.
- **All days, planning level:** baseline 16.72%, A 12.26%, B 10.95% (10.7% lower than A).
- **SKU x store x day:** festival WAPE A 35.81% vs B 34.97%. The noise floor (a perfect model that knows true expected demand) is 34.28%, so B closes **54.9% of the reducible error** A leaves. Daily SKU-store sales are mostly irreducible noise; the signal shows up at planning level.

## Planning level: store x category x day (WAPE)

### Overall

| Segment | Baseline | A | B | Floor | A bias | B bias |
|---|---:|---:|---:|---:|---:|---:|
| All days | 16.7 | 12.3 | 10.9 | 11.1 | -3.4 | -1.0 |
| Major festival windows | 18.8 | 15.2 | 12.4 | 11.3 | -6.6 | -1.8 |
| Outside festivals | 16.3 | 11.7 | 10.7 | 11.1 | -2.8 | -0.9 |

### By festival

| Segment | Baseline | A | B | Floor | A bias | B bias |
|---|---:|---:|---:|---:|---:|---:|
| Christmas | 16.0 | 12.8 | 10.9 | 10.8 | -7.5 | -1.8 |
| Diwali | 20.4 | 18.3 | 13.6 | 11.4 | -8.2 | -4.1 |
| Durga Puja | 18.5 | 15.8 | 15.3 | 10.9 | -6.8 | -3.4 |
| Dussehra | 17.4 | 12.2 | 10.7 | 10.5 | -3.5 | -0.0 |
| Eid al-Adha | 17.2 | 13.4 | 11.5 | 10.2 | -6.5 | -0.9 |
| Eid al-Fitr | 19.8 | 14.4 | 12.8 | 11.8 | -5.5 | -1.1 |
| Ganesh Chaturthi | 18.7 | 14.7 | 12.2 | 11.6 | -2.3 | +0.7 |
| Gudi Padwa / Ugadi | 18.3 | 13.8 | 12.8 | 11.8 | -8.3 | +0.2 |
| Holi | 20.2 | 15.1 | 12.2 | 11.3 | -7.5 | -0.5 |
| Makar Sankranti / Pongal | 17.0 | 14.3 | 12.3 | 11.3 | -9.3 | -0.9 |
| Onam | 19.0 | 14.8 | 13.0 | 11.2 | -7.4 | -3.7 |
| Raksha Bandhan | 18.1 | 13.3 | 11.7 | 11.7 | -3.8 | +0.6 |

### Festival windows by category

| Segment | Baseline | A | B | Floor | A bias | B bias |
|---|---:|---:|---:|---:|---:|---:|
| bakery | 18.9 | 14.0 | 13.4 | 12.9 | -3.3 | -1.1 |
| beverages | 18.3 | 15.4 | 12.7 | 10.5 | -7.4 | -1.7 |
| dairy | 19.1 | 15.2 | 11.5 | 12.5 | -7.4 | -2.9 |
| fresh_produce | 15.5 | 11.4 | 10.5 | 10.2 | -3.4 | -1.0 |
| ice_cream | 27.2 | 20.4 | 19.7 | 18.4 | -2.9 | -0.7 |
| personal_care | 18.4 | 14.7 | 12.9 | 11.9 | -4.7 | -0.5 |
| snacks | 22.4 | 19.9 | 14.5 | 9.5 | -11.6 | -3.2 |
| staples | 14.8 | 12.3 | 10.1 | 8.4 | -5.2 | -0.7 |
| sweets_dry_fruits | 30.5 | 29.0 | 18.7 | 25.3 | -17.6 | -2.6 |
| tea_coffee | 20.3 | 15.4 | 14.2 | 13.4 | -4.1 | -0.3 |

### By category (all days)

| Segment | Baseline | A | B | Floor | A bias | B bias |
|---|---:|---:|---:|---:|---:|---:|
| bakery | 18.0 | 12.9 | 12.7 | 12.7 | -2.0 | -0.8 |
| beverages | 16.7 | 12.6 | 11.5 | 10.6 | -3.5 | -0.6 |
| dairy | 16.2 | 11.5 | 10.4 | 12.4 | -3.0 | -1.5 |
| fresh_produce | 13.8 | 10.0 | 9.3 | 9.8 | -2.4 | -1.2 |
| ice_cream | 26.4 | 19.4 | 18.9 | 17.7 | -1.8 | -0.3 |
| personal_care | 18.7 | 13.6 | 12.3 | 12.0 | -4.3 | -0.6 |
| snacks | 17.5 | 13.5 | 11.0 | 9.7 | -4.8 | -1.1 |
| staples | 14.8 | 10.7 | 8.8 | 8.3 | -4.3 | -0.7 |
| sweets_dry_fruits | 26.1 | 19.6 | 16.4 | 18.9 | -4.2 | -1.2 |
| tea_coffee | 20.3 | 14.8 | 13.7 | 13.3 | -4.3 | -0.9 |

## SKU x store x day (WAPE)

### Overall

| Segment | Baseline | A | B | Floor | A bias | B bias |
|---|---:|---:|---:|---:|---:|---:|
| All days | 49.4 | 35.0 | 34.6 | 34.4 | -3.4 | -1.0 |
| Major festival windows | 49.1 | 35.8 | 35.0 | 34.3 | -6.6 | -1.8 |
| Outside festivals | 49.5 | 34.8 | 34.6 | 34.5 | -2.8 | -0.9 |

### By festival

| Segment | Baseline | A | B | Floor | A bias | B bias |
|---|---:|---:|---:|---:|---:|---:|
| Christmas | 48.3 | 34.5 | 34.3 | 34.0 | -7.5 | -1.8 |
| Diwali | 49.4 | 37.2 | 35.3 | 34.3 | -8.2 | -4.1 |
| Durga Puja | 48.8 | 35.8 | 35.8 | 34.4 | -6.8 | -3.4 |
| Dussehra | 49.1 | 34.9 | 34.8 | 34.4 | -3.5 | -0.0 |
| Eid al-Adha | 47.9 | 34.8 | 34.8 | 33.8 | -6.5 | -0.9 |
| Eid al-Fitr | 50.8 | 36.0 | 35.4 | 34.8 | -5.5 | -1.1 |
| Ganesh Chaturthi | 49.8 | 35.6 | 34.8 | 34.2 | -2.3 | +0.7 |
| Gudi Padwa / Ugadi | 48.7 | 35.0 | 35.4 | 34.7 | -8.3 | +0.2 |
| Holi | 48.9 | 35.7 | 35.1 | 34.2 | -7.5 | -0.5 |
| Makar Sankranti / Pongal | 49.3 | 36.0 | 35.7 | 35.3 | -9.3 | -0.9 |
| Onam | 48.5 | 35.1 | 34.7 | 33.9 | -7.4 | -3.7 |
| Raksha Bandhan | 47.8 | 34.6 | 34.3 | 33.7 | -3.8 | +0.6 |

### Festival windows by category

| Segment | Baseline | A | B | Floor | A bias | B bias |
|---|---:|---:|---:|---:|---:|---:|
| bakery | 49.7 | 35.8 | 35.7 | 35.0 | -3.3 | -1.1 |
| beverages | 49.6 | 36.6 | 36.0 | 34.8 | -7.4 | -1.7 |
| dairy | 46.5 | 33.3 | 32.1 | 32.4 | -7.4 | -2.9 |
| fresh_produce | 44.9 | 31.6 | 31.4 | 31.1 | -3.4 | -1.0 |
| ice_cream | 55.0 | 39.8 | 39.5 | 38.6 | -2.9 | -0.7 |
| personal_care | 58.3 | 42.8 | 42.6 | 41.8 | -4.7 | -0.5 |
| snacks | 50.3 | 38.5 | 36.4 | 34.2 | -11.6 | -3.2 |
| staples | 47.4 | 34.4 | 34.0 | 33.0 | -5.2 | -0.7 |
| sweets_dry_fruits | 70.7 | 54.7 | 51.2 | 54.6 | -17.6 | -2.6 |
| tea_coffee | 57.2 | 41.8 | 41.7 | 40.9 | -4.1 | -0.3 |

### By category (all days)

| Segment | Baseline | A | B | Floor | A bias | B bias |
|---|---:|---:|---:|---:|---:|---:|
| bakery | 49.7 | 35.4 | 35.4 | 35.1 | -2.0 | -0.8 |
| beverages | 50.2 | 36.1 | 35.9 | 35.2 | -3.5 | -0.6 |
| dairy | 46.6 | 32.1 | 31.8 | 32.4 | -3.0 | -1.5 |
| fresh_produce | 44.8 | 31.1 | 30.9 | 30.9 | -2.4 | -1.2 |
| ice_cream | 54.7 | 39.6 | 39.4 | 38.5 | -1.8 | -0.3 |
| personal_care | 59.3 | 42.5 | 42.4 | 41.9 | -4.3 | -0.6 |
| snacks | 50.4 | 36.3 | 35.5 | 34.7 | -4.8 | -1.1 |
| staples | 47.9 | 34.1 | 33.8 | 33.3 | -4.3 | -0.7 |
| sweets_dry_fruits | 76.6 | 55.1 | 53.9 | 54.9 | -4.2 | -1.2 |
| tea_coffee | 57.8 | 41.7 | 41.6 | 41.0 | -4.3 | -0.9 |
