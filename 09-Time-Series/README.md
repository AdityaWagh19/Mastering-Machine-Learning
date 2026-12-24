# 09-Time-Series: US Power Grid Load Forecasting

End-to-end time-series forecasting comparing **ARIMA**, **SARIMA**, and **Prophet** on **Hourly Energy Consumption (PJM Interconnection — PJME)**.

---

## 1. Dataset Card

| Property | Detail |
| :--- | :--- |
| **Source** | Kaggle — [`robikscube/hourly-energy-consumption`](https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption) |
| **Series** | `PJME_hourly.csv` (resampled to daily mean MW) |
| **Split** | Chronological holdout (final 90 days as test horizon—no random shuffling) |

---

## 2. Theoretical Foundations

Time-series forecasting respects temporal order: we never shuffle observations randomly, and we test **stationarity** (ADF test) and **trend/seasonal structure** (STL decomposition) before modeling.

### 2.1 ARIMA$(p, d, q)$
- **How it works:** Applies $d$ differencing steps to stabilize the mean, then predicts future values from $p$ past lags (AR) and $q$ past forecast errors (MA).
- **Advantages:** Solid statistical foundation, confidence intervals, fast on univariate series with short horizons.
- **Disadvantages:** Cannot model repeating seasonal cycles on its own; long-horizon forecasts quickly revert to a flat trend.
- **When to use:** Short-term forecasting on non-seasonal or deseasonalized series.

### 2.2 SARIMA$(p, d, q)(P, D, Q)_s$
- **How it works:** Extends ARIMA with seasonal differencing, AR, and MA terms at period $s = 7$ days so the model explicitly captures weekday vs. weekend demand drops.
- **Advantages:** Captures both short-term autocorrelation and repeating weekly cycles accurately.
- **Disadvantages:** Slow parameter search when $(p,d,q)(P,D,Q)$ grow; struggles with *multiple* overlapping seasonalities (e.g., weekly + yearly simultaneously).
- **When to use:** Univariate series with a single dominant seasonal period.

### 2.3 Prophet (Generalized Additive Model)
- **How it works:** Decomposes the series into trend, Fourier seasonality, and holiday effects:
  $$y(t) = g(t) + s(t) + h(t) + \varepsilon_t$$
- **Advantages:** Handles **multiple overlapping seasonalities** (weekly + yearly) out of the box, tolerates missing dates/outliers, and requires minimal statistical tuning.
- **Disadvantages:** Less accurate than SARIMA on very short-term lag dynamics (tomorrow vs. today); assumes additive/multiplicative smoothness.
- **When to use:** Business/utility forecasting over weeks or months with strong calendar and multi-seasonal patterns.

---

## 3. Pipeline Architecture

```mermaid
flowchart LR
    A["PJME_hourly.csv"] --> B["Sort, Deduplicate & Resample Daily Mean"]
    B --> C["ADF Stationarity Test + STL Decomposition"]
    C --> D["Chronological Split (Final 90 Days Test)"]
    D --> E["ARIMA(2,1,2) | SARIMA(1,1,1)(1,1,1,7) | Prophet"]
    E --> F["Evaluate RMSE, MAE, MAPE + Forecast Plot"]
```

---

## 4. Setup & Execution

Open [walkthrough.ipynb](./walkthrough.ipynb) in Jupyter or Google Colab and run all cells top-to-bottom.
