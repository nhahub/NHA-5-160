# Smart Farm Decision Support System (SF-DSS) — Phase 2 EDA Summary

## 1. Dataset Overview
- **Crop Recommendation Dataset (`crop_features.csv`)**: 2,200 rows, 22 unique crops, 13 input features.
- **Historical Yield Dataset (`yield_clean.csv`)**: 28,242 rows, 10 unique crops across 101 countries (1990–2013).

## 2. Soil & Climate Correlations (Crop Recommendation)
Top feature correlations (Pearson *r*):
- `P` vs `K`: **0.736**
- `N` vs `P`: **-0.231**
- `temperature` vs `humidity`: **0.205**
- `K` vs `humidity`: **0.191**
- `N` vs `humidity`: **0.191**

## 3. Nutrient (NPK) Insights Across Crops
- **Highest total NPK requirement**: `grapes` (mean `NPK_sum` = 355.8)
- **Lowest total NPK requirement**: `orange` (mean `NPK_sum` = 46.1)

## 4. Historical Yield Statistics (tonnes/ha)
| Crop | Records | Mean Yield (t/ha) | Median Yield (t/ha) | Max Yield (t/ha) |
|---|---:|---:|---:|---:|
| potatoes | 4,276 | 19.98 | 18.23 | 50.14 |
| cassava | 2,045 | 15.05 | 12.82 | 38.58 |
| sweet potatoes | 2,890 | 11.91 | 9.99 | 40.00 |
| yams | 847 | 11.41 | 9.26 | 25.00 |
| plantains | 556 | 10.60 | 8.99 | 41.85 |
| rice | 3,388 | 4.07 | 3.59 | 10.39 |
| maize | 4,121 | 3.63 | 2.54 | 20.76 |
| wheat | 3,857 | 3.01 | 2.55 | 9.94 |
| sorghum | 3,039 | 1.86 | 1.29 | 20.60 |
| soybeans | 3,223 | 1.67 | 1.55 | 4.16 |

### Yield Correlations with Climate & Pesticides
- `rainfall_mm` vs `yield_tonnes_per_ha`: **0.001**
- `avg_temp` vs `yield_tonnes_per_ha`: **-0.115**
- `pesticides_tonnes` vs `yield_tonnes_per_ha`: **0.064**

## 5. Egypt Yield Breakdown
- Total Egypt records: **322** (mean rainfall: 51.0 mm/yr, mean temp: 21.64 °C).

| Crop (Egypt) | Records | Mean Yield (t/ha) | Max Yield (t/ha) |
|---|---:|---:|---:|
| sweet potatoes | 46 | 26.14 | 33.68 |
| potatoes | 46 | 23.54 | 26.85 |
| rice | 46 | 8.92 | 10.07 |
| maize | 46 | 7.21 | 8.37 |
| wheat | 46 | 6.00 | 6.67 |
| sorghum | 46 | 5.31 | 5.80 |
| soybeans | 46 | 2.94 | 3.62 |

## 6. Engineered Features (`data/processed/crop_features.csv`)
- `NPK_sum`: Total macronutrient sum (`N + P + K`).
- `N_to_P_ratio`: Ratio of Nitrogen to Phosphorus (`N / P`, 0 if `P == 0`).
- `N_to_K_ratio`: Ratio of Nitrogen to Potassium (`N / K`, 0 if `K == 0`).
- `P_to_K_ratio`: Ratio of Phosphorus to Potassium (`P / K`, 0 if `K == 0`).
- `temp_humidity_index`: Heat-moisture interaction (`temperature * humidity / 100.0`).
- `rainfall_temp_ratio`: Moisture availability per unit temperature (`rainfall / temperature`).

## 7. Generated Visualizations (`reports/figures/`)
- `soil_climate_correlation.png`
- `npk_by_crop.png`
- `yield_trends_by_crop.png`
- `climate_vs_yield.png`
