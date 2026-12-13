# Data quality report

Period: 2023-01-01 to 2025-12-31

| Check | Before cleaning | After cleaning |
|-------|----------------:|---------------:|
| Rows | 109,819 | 109,600 |
| Duplicate rows | 219 | 0 |
| Same date/store/product, different values | 0 | 0 |
| Missing units_sold | 109 | 0 |
| Missing unit_price | 0 | 0 |
| Missing temperature_c | 550 | 0 |
| units_sold spikes | 109 | 0 |
| Negative units_sold | 0 | 0 |
| Price <= 0 | 0 | 0 |
| Discount outside 0-100 | 0 | 0 |
| promo_flag does not match discount | 0 | 0 |
| Temperature outside 0-50 C | 0 | 0 |
| Unknown store ids | 0 | 0 |
| Unknown product ids | 0 | 0 |
| Missing store/product/day rows | 0 | 0 |
