# 📊 EconoScope — India's Multi-Dimensional Economic Stress Index

> A production-grade data analytics project that engineers a custom composite index to measure India's macro-economic health across 10 years (2015–2024), using Python, SQLite, and machine learning preprocessing.

---

## 🧠 What Makes This Unique

Most data analytics projects just visualise existing datasets. EconoScope goes further:

- **Invents a new metric** — the Economic Stress Score (ESS), a weighted composite index built from 5 macro stress indicators minus 2 stabilisers
- **Detects anomalies statistically** — hybrid Z-score + IQR detection across 5 indicators
- **Uses advanced SQL** — window functions, CTEs, self-joins, and RANK() OVER PARTITION BY
- **Tells a story** — every chart reveals a real finding (COVID shock, Bihar poverty lock-in, Fuel-Forex feedback loop)

---

## 🏗️ Architecture

```
econoscope/
├── econoscope_engine.py      ← Python pipeline (data → SQL → ML → JSON)
├── dashboard/
│   └── EconoScope_Dashboard.html  ← Interactive browser dashboard
├── data/
│   └── econoscope.db         ← SQLite data warehouse (auto-generated)
├── output/
│   └── analytics_output.json ← Structured output from engine
├── requirements.txt
└── README.md
```

---

## ⚙️ Tech Stack

| Layer | Tools |
|---|---|
| Data Engineering | `pandas`, `numpy`, `SQLite3` |
| Statistics & ML | `scikit-learn` (StandardScaler), `scipy.stats` |
| SQL | Window functions, CTEs, self-joins, RANK() OVER |
| Visualisation | `Chart.js`, SVG heatmap, interactive HTML |
| Anomaly Detection | Hybrid Z-score (>2.5σ) + IQR outlier method |

---

## 🗃️ Database Schema

```sql
macro_indicators   -- 120 rows · 10 macro variables per month
state_metrics      -- 1800 rows · 15 states × 120 months
stress_scores      -- 120 rows · ESS raw + normalised + band
anomalies          -- detected outliers with Z-scores
```

---

## 📐 Economic Stress Score (ESS) Formula

```
ESS = (CPI×0.30 + Unemployment×0.25 + Fuel×0.20 + Forex×0.15 + FiscalDeficit×0.10)
    − 0.3 × (CreditGrowth×0.50 + IIPGrowth×0.50)
```

Each variable is Z-score normalised before weighting. Final score scaled to **0–100**.

| Score Range | Band |
|---|---|
| 0 – 24 | 🟢 Low |
| 25 – 49 | 🟡 Moderate |
| 50 – 74 | 🟠 High |
| 75 – 100 | 🔴 Critical |

---

## 🔍 SQL Highlights

### 3-Month Rolling Average (Window Function)
```sql
SELECT period, ess_normalised,
       AVG(ess_normalised) OVER (
           ORDER BY period
           ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
       ) AS rolling_3m_avg
FROM stress_scores;
```

### Year-over-Year CPI Change (Self-Join)
```sql
WITH base AS (SELECT period, year, month, cpi_inflation FROM macro_indicators),
lagged AS (
    SELECT b.period, b.cpi_inflation AS current_cpi, prev.cpi_inflation AS prev_year_cpi
    FROM base b
    JOIN base prev ON b.month = prev.month AND b.year = prev.year + 1
)
SELECT period, ROUND((current_cpi - prev_year_cpi) / prev_year_cpi * 100, 2) AS yoy_pct_change
FROM lagged;
```

### Top 3 High-Poverty States Per Year (RANK + PARTITION BY)
```sql
SELECT year_part, state, avg_poverty FROM (
    SELECT SUBSTR(period,1,4) AS year_part, state,
           ROUND(AVG(poverty_rate),2) AS avg_poverty,
           RANK() OVER (PARTITION BY SUBSTR(period,1,4) ORDER BY AVG(poverty_rate) DESC) AS rnk
    FROM state_metrics
    GROUP BY SUBSTR(period,1,4), state
) WHERE rnk <= 3;
```

---

## 🚨 Anomaly Detection Logic

```python
# Hybrid method: flag if EITHER condition is true
z_scores = np.abs(stats.zscore(series))       # Condition 1: Z > 2.5
q1, q3   = np.percentile(series, [25, 75])
iqr_flag = (series < q1 - 1.5*IQR) | (series > q3 + 1.5*IQR)  # Condition 2: IQR outlier

if z > 2.5 or iqr_flag:
    log_anomaly(period, indicator, value, z_score, direction)
```

**Result:** 16 anomalies detected — all clustered in Apr–Oct 2020 (COVID shock), confirming the model's validity.

---

## 💡 Key Findings

1. **COVID Shock (Jun 2020): ESS = 100.0** — Unemployment hit 4.1σ above mean while IIP Growth collapsed 4.0σ below, simultaneously flagged by anomaly detector

2. **Fiscal Deficit × Unemployment correlation = 0.909** — strongest relationship in dataset; rising deficit is a leading indicator of unemployment

3. **Fuel × Forex correlation = 0.901** — imported crude and rupee depreciation form a near-perfect feedback loop

4. **Post-COVID structural shift** — ESS baseline rose permanently from ~10 (2015–18) to ~37 (2022–24), indicating lasting macro-economic stress

5. **Bihar poverty lock-in (SQL RANK)** — Bihar ranked #1 highest poverty state every single year for 10 years; no inter-year mobility detected

---

## 🚀 How to Run

### 1. Install dependencies
```bash
pip install pandas numpy scipy scikit-learn plotly
```

### 2. Run the Python engine
```bash
python econoscope_engine.py
```

This generates:
- `econoscope.db` — SQLite data warehouse
- `analytics_output.json` — structured analysis output

### 3. Open the dashboard
Open `dashboard/EconoScope_Dashboard.html` in any browser. No server needed.

---

## 📦 requirements.txt

```
pandas>=2.0.0
numpy>=1.24.0
scipy>=1.10.0
scikit-learn>=1.2.0
```

---

## 👤 Author

Built as a portfolio project to demonstrate end-to-end data analytics skills:
**Python · SQL · Statistics · Machine Learning · Data Storytelling**

---

## 📌 Interview Talking Points

- "I designed a custom composite index, not just visualised an existing one"
- "I used SQL window functions — RANK() OVER, AVG() OVER with ROWS BETWEEN — for time-series analysis"
- "My anomaly detector uses a hybrid approach combining Z-scores and IQR, making it more robust than either method alone"
- "The project covers the full pipeline: data generation → warehousing → statistical modelling → visualisation"
