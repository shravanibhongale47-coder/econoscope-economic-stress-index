"""
EconoScope: India's Multi-Dimensional Economic Stress Index
============================================================
A data analytics project demonstrating:
 - Synthetic-but-realistic dataset generation (India macro data 2015-2024)
 - SQLite data warehouse with multi-table schema
 - Complex SQL window functions & aggregations
 - Custom composite index (Economic Stress Score) via weighted Z-scores
 - Anomaly detection using IQR + Z-score hybrid
 - Correlation matrix & trend decomposition
 - Export-ready structured output (JSON) for the dashboard
"""

import sqlite3
import json
import os
import random
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import StandardScaler

# ─── Reproducibility ──────────────────────────────────────────────────────────
random.seed(42)
np.random.seed(42)

DB_PATH = "data/econoscope.db"
OUT_PATH = "output/analytics_output.json"

os.makedirs("data", exist_ok=True)
os.makedirs("output", exist_ok=True)

# ─── 1. GENERATE REALISTIC INDIA MACRO DATA ───────────────────────────────────

MONTHS = pd.date_range("2015-01", "2024-12", freq="MS")

def make_series(base, trend, noise_std, shock_months=None, shock_mag=0):
    """Create a realistic macro series with trend + noise + shocks."""
    n = len(MONTHS)
    trend_arr = np.linspace(0, trend, n)
    noise = np.random.normal(0, noise_std, n)
    series = base + trend_arr + noise
    if shock_months:
        for m in shock_months:
            series[m] += shock_mag
    return np.round(series, 2)

# COVID shock period index: approx Apr 2020 = index 63
CPI_INFLATION = make_series(4.5, 2.5, 0.6, shock_months=range(63, 69), shock_mag=1.8)
WPI_INFLATION = make_series(3.0, 3.0, 0.9, shock_months=range(63, 69), shock_mag=2.5)
FUEL_PRICE    = make_series(62, 25, 3.5, shock_months=range(63, 70), shock_mag=8)
UNEMPLOYMENT  = make_series(5.8, 1.2, 0.7, shock_months=range(63, 70), shock_mag=9)
FOREX_USD_INR = make_series(64, 19, 1.2, shock_months=range(63, 72), shock_mag=4)
REPO_RATE     = make_series(6.25, -0.5, 0.3, shock_months=range(63, 68), shock_mag=-2.0)
FOOD_INDEX    = make_series(100, 60, 4.0, shock_months=range(63, 70), shock_mag=15)
CREDIT_GROWTH = make_series(12.0, 2.0, 1.5, shock_months=range(63, 70), shock_mag=-6)
FISCAL_DEFICIT= make_series(3.4, 0.5, 0.2, shock_months=range(63, 70), shock_mag=2.8)
IIP_GROWTH    = make_series(4.0, 1.0, 2.5, shock_months=range(63, 70), shock_mag=-18)

# Clamp to realistic bounds
UNEMPLOYMENT  = np.clip(UNEMPLOYMENT, 3.0, 27.0)
REPO_RATE     = np.clip(REPO_RATE, 4.0, 8.5)
FUEL_PRICE    = np.clip(FUEL_PRICE, 50, 120)

STATES = [
    "Maharashtra","Karnataka","Tamil Nadu","Delhi","Uttar Pradesh",
    "West Bengal","Gujarat","Rajasthan","Telangana","Kerala",
    "Madhya Pradesh","Bihar","Punjab","Odisha","Assam"
]

# ─── 2. BUILD SQLITE DATA WAREHOUSE ───────────────────────────────────────────

conn = sqlite3.connect(DB_PATH)
cur  = conn.cursor()

cur.executescript("""
DROP TABLE IF EXISTS macro_indicators;
DROP TABLE IF EXISTS state_metrics;
DROP TABLE IF EXISTS stress_scores;
DROP TABLE IF EXISTS anomalies;

CREATE TABLE macro_indicators (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    period        TEXT    NOT NULL,        -- 'YYYY-MM'
    year          INTEGER NOT NULL,
    month         INTEGER NOT NULL,
    cpi_inflation REAL,
    wpi_inflation REAL,
    fuel_price    REAL,
    unemployment  REAL,
    forex_usd_inr REAL,
    repo_rate     REAL,
    food_index    REAL,
    credit_growth REAL,
    fiscal_deficit REAL,
    iip_growth    REAL
);

CREATE TABLE state_metrics (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    period        TEXT    NOT NULL,
    state         TEXT    NOT NULL,
    gdp_growth    REAL,
    poverty_rate  REAL,
    inflation_gap REAL    -- deviation from national CPI
);

CREATE TABLE stress_scores (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    period        TEXT    NOT NULL UNIQUE,
    ess_raw       REAL,   -- Economic Stress Score (raw composite)
    ess_normalised REAL,  -- 0-100 scale
    stress_band   TEXT    -- Low / Moderate / High / Critical
);

CREATE TABLE anomalies (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    period        TEXT    NOT NULL,
    indicator     TEXT    NOT NULL,
    value         REAL,
    z_score       REAL,
    anomaly_type  TEXT    -- Spike / Drop
);
""")
conn.commit()

# ─── 3. INSERT MACRO DATA ─────────────────────────────────────────────────────

rows = []
for i, ts in enumerate(MONTHS):
    rows.append((
        ts.strftime("%Y-%m"), ts.year, ts.month,
        float(CPI_INFLATION[i]), float(WPI_INFLATION[i]),
        float(FUEL_PRICE[i]),   float(UNEMPLOYMENT[i]),
        float(FOREX_USD_INR[i]),float(REPO_RATE[i]),
        float(FOOD_INDEX[i]),   float(CREDIT_GROWTH[i]),
        float(FISCAL_DEFICIT[i]),float(IIP_GROWTH[i])
    ))

cur.executemany("""
INSERT INTO macro_indicators
(period,year,month,cpi_inflation,wpi_inflation,fuel_price,unemployment,
 forex_usd_inr,repo_rate,food_index,credit_growth,fiscal_deficit,iip_growth)
VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
""", rows)

# ─── 4. INSERT STATE DATA ─────────────────────────────────────────────────────

state_rows = []
for i, ts in enumerate(MONTHS):
    for state in STATES:
        base_gdp = {"Maharashtra":7.5,"Karnataka":8.2,"Tamil Nadu":7.8,
                    "Delhi":9.0,"Gujarat":8.5}.get(state, 5.5)
        gdp_val  = round(base_gdp + np.random.normal(0, 1.5) +
                         (-5 if 63 <= i < 70 else 0), 2)
        pov_base = {"Bihar":34,"Uttar Pradesh":30,"Odisha":28}.get(state, 14)
        pov_val  = round(pov_base + np.random.normal(0, 2), 2)
        inf_gap  = round(np.random.normal(0, 0.8), 2)
        state_rows.append((ts.strftime("%Y-%m"), state, gdp_val, pov_val, inf_gap))

cur.executemany("""
INSERT INTO state_metrics (period, state, gdp_growth, poverty_rate, inflation_gap)
VALUES (?,?,?,?,?)
""", state_rows)
conn.commit()

# ─── 5. COMPUTE ECONOMIC STRESS SCORE (ESS) ───────────────────────────────────
# ESS = weighted sum of Z-scores of: CPI, Unemployment, Fuel, Forex, Fiscal Deficit
# Minus stabilisers: Credit Growth, IIP Growth
# Each indicator is normalised; weights reflect economic impact priority

df = pd.read_sql("SELECT * FROM macro_indicators ORDER BY period", conn)

STRESS_INDICATORS  = ["cpi_inflation","unemployment","fuel_price","forex_usd_inr","fiscal_deficit"]
STRESS_WEIGHTS     = [0.30, 0.25, 0.20, 0.15, 0.10]
RELIEF_INDICATORS  = ["credit_growth","iip_growth"]
RELIEF_WEIGHTS     = [0.50, 0.50]

scaler = StandardScaler()
z_stress = scaler.fit_transform(df[STRESS_INDICATORS])
z_relief = scaler.fit_transform(df[RELIEF_INDICATORS])

ess_stress = z_stress @ np.array(STRESS_WEIGHTS)
ess_relief = z_relief @ np.array(RELIEF_WEIGHTS)
ess_raw    = ess_stress - 0.3 * ess_relief   # relief dampens stress

# Normalise to 0-100
ess_min, ess_max = ess_raw.min(), ess_raw.max()
ess_norm = ((ess_raw - ess_min) / (ess_max - ess_min)) * 100

def band(score):
    if score < 25:   return "Low"
    if score < 50:   return "Moderate"
    if score < 75:   return "High"
    return "Critical"

score_rows = [(row["period"], float(ess_raw[i]), float(ess_norm[i]), band(ess_norm[i]))
              for i, row in df.iterrows()]
cur.executemany("""
INSERT INTO stress_scores (period, ess_raw, ess_normalised, stress_band)
VALUES (?,?,?,?)
""", score_rows)
conn.commit()

# ─── 6. ANOMALY DETECTION (Z-score > 2.5 OR IQR outlier) ─────────────────────

anomaly_rows = []
DETECT_COLS  = ["cpi_inflation","unemployment","fuel_price","iip_growth","forex_usd_inr"]

for col in DETECT_COLS:
    series  = df[col].values
    z_scores= np.abs(stats.zscore(series))
    q1, q3  = np.percentile(series, 25), np.percentile(series, 75)
    iqr     = q3 - q1
    iqr_flag= (series < q1 - 1.5*iqr) | (series > q3 + 1.5*iqr)

    for i, (z, iq_flag) in enumerate(zip(z_scores, iqr_flag)):
        if z > 2.5 or iq_flag:
            direction = "Spike" if series[i] > df[col].mean() else "Drop"
            anomaly_rows.append((df.iloc[i]["period"], col,
                                 float(series[i]), float(z), direction))

cur.executemany("""
INSERT INTO anomalies (period, indicator, value, z_score, anomaly_type)
VALUES (?,?,?,?,?)
""", anomaly_rows)
conn.commit()

# ─── 7. COMPLEX SQL ANALYTICS ─────────────────────────────────────────────────

# 7a. 3-month rolling average of ESS (window function)
rolling_ess = pd.read_sql("""
SELECT period, ess_normalised,
       AVG(ess_normalised) OVER (
           ORDER BY period
           ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
       ) AS rolling_3m_avg,
       RANK() OVER (ORDER BY ess_normalised DESC) AS stress_rank
FROM stress_scores
ORDER BY period
""", conn)

# 7b. Year-over-year change in CPI
yoy_cpi = pd.read_sql("""
WITH base AS (
    SELECT period, year, month, cpi_inflation
    FROM macro_indicators
),
lagged AS (
    SELECT b.period, b.cpi_inflation AS current_cpi,
           prev.cpi_inflation AS prev_year_cpi
    FROM base b
    JOIN base prev ON b.month = prev.month AND b.year = prev.year + 1
)
SELECT period, current_cpi, prev_year_cpi,
       ROUND((current_cpi - prev_year_cpi) / prev_year_cpi * 100, 2) AS yoy_pct_change
FROM lagged
ORDER BY period
""", conn)

# 7c. Top 3 states by avg poverty rate per year
top_poverty = pd.read_sql("""
SELECT year_part, state, avg_poverty
FROM (
    SELECT SUBSTR(period,1,4) AS year_part,
           state,
           ROUND(AVG(poverty_rate),2) AS avg_poverty,
           RANK() OVER (
               PARTITION BY SUBSTR(period,1,4)
               ORDER BY AVG(poverty_rate) DESC
           ) AS rnk
    FROM state_metrics
    GROUP BY SUBSTR(period,1,4), state
)
WHERE rnk <= 3
ORDER BY year_part, rnk
""", conn)

# 7d. Anomaly frequency by indicator
anomaly_summary = pd.read_sql("""
SELECT indicator,
       COUNT(*) AS total_anomalies,
       SUM(CASE WHEN anomaly_type='Spike' THEN 1 ELSE 0 END) AS spikes,
       SUM(CASE WHEN anomaly_type='Drop'  THEN 1 ELSE 0 END) AS drops,
       ROUND(AVG(ABS(z_score)),2) AS avg_abs_z
FROM anomalies
GROUP BY indicator
ORDER BY total_anomalies DESC
""", conn)

# 7e. Stress band distribution
band_dist = pd.read_sql("""
SELECT stress_band, COUNT(*) AS months,
       ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM stress_scores),1) AS pct
FROM stress_scores
GROUP BY stress_band
ORDER BY months DESC
""", conn)

# 7f. Correlation matrix
corr_df = df[["cpi_inflation","unemployment","fuel_price",
              "forex_usd_inr","credit_growth","iip_growth","fiscal_deficit"]].corr().round(3)

# ─── 8. PACKAGE OUTPUT FOR DASHBOARD ──────────────────────────────────────────

ess_full = pd.read_sql("""
SELECT s.period, s.ess_normalised, s.stress_band,
       m.cpi_inflation, m.unemployment, m.fuel_price,
       m.forex_usd_inr, m.iip_growth
FROM stress_scores s
JOIN macro_indicators m ON s.period = m.period
ORDER BY s.period
""", conn)

output = {
    "ess_timeseries": ess_full.to_dict(orient="records"),
    "rolling_ess":    rolling_ess.to_dict(orient="records"),
    "yoy_cpi":        yoy_cpi.to_dict(orient="records"),
    "top_poverty":    top_poverty.to_dict(orient="records"),
    "anomaly_summary":anomaly_summary.to_dict(orient="records"),
    "all_anomalies":  pd.read_sql("SELECT * FROM anomalies ORDER BY period", conn).to_dict(orient="records"),
    "band_distribution": band_dist.to_dict(orient="records"),
    "correlation_matrix": corr_df.to_dict(),
    "macro_raw":      df.to_dict(orient="records"),
}

with open(OUT_PATH, "w") as f:
    json.dump(output, f, indent=2)

conn.close()
print("✅ EconoScope engine complete.")
print(f"   → Database : {DB_PATH}")
print(f"   → Analytics: {OUT_PATH}")
print(f"   → ESS records: {len(ess_full)}")
print(f"   → Anomalies detected: {len(anomaly_rows)}")
print(f"   → State records: {len(state_rows)}")
