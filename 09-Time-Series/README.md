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

### 2.0 Overview
**Time-series forecasting** models sequentially ordered observations $y_1, y_2, \dots, y_T$ to predict future values from historical dynamics. Unlike standard tabular problems, observations are autocorrelated and non-exchangeable, requiring **chronological train/test splits** and explicit modeling of **trend**, **seasonality**, and **stationarity**.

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
    A["Hourly Load Series"] --> B["Daily Resampling & Stationarity"]
    B --> C["Chronological Split"]
    C --> D["ARIMA, SARIMA & Prophet"]
    D --> E["RMSE, MAE & MAPE"]
```

---

## 4. Inputs & Outputs

| Submodel / Forecaster | Input Type | Features / Data Used | Output Type | What Is Produced |
| :--- | :--- | :--- | :--- | :--- |
| **ARIMA`(2,1,2)`** | Chronological univariate daily series | Historical daily mean `PJME_MW` (no seasonal terms) | 90-day future MW sequence | Short-memory trend forecast + RMSE, MAE, MAPE |
| **SARIMA`(1,1,1)(1,1,1,7)`** | Chronological univariate daily series | Historical `PJME_MW` + 7-day seasonal lag/diff terms | 90-day future MW sequence | Weekly-seasonal load forecast capturing weekday/weekend dips |
| **Prophet** | `(ds, y)` dataframe (timestamp + daily MW) | Piecewise-linear trend + weekly & yearly Fourier seasonality | 90-day future MW (`yhat`) | Multi-seasonal load forecast capturing both weekly & annual peaks |

**Key Design Choices:**
- **Chronological Split vs. Random Split:** Random shuffling leaks future load into training; holding out the final 90 days evaluates true forward forecasting.
- **Daily Mean Resampling:** Reduces 4+ years of hourly noise to ~1,600 daily points so ARIMA/SARIMA converge cleanly in seconds.

---

## 5. Setup & Execution

Open [walkthrough.ipynb](./walkthrough.ipynb) in Jupyter or Google Colab and run all cells top-to-bottom.
---

## 6. Key Terms & Concepts

| Concept | What It Is & Why It's Used | Common Types / Choice Used Here |
| :--- | :--- | :--- |
| **Time-Series Components** | Breaks sequential observations into interpretable structural patterns over time. | **Trend** (long-term direction), **Seasonality** (fixed-period cycles), **Cyclicality** (irregular multi-year swings), **Remainder** (noise). |
| **Stationarity & Unit-Root Testing** | Stationarity means statistical properties (mean, variance) stay constant over time, which ARIMA/SARIMA require. | **ADF Test** (tests for unit-root non-stationarity), **Differencing ($d$)** ($y_t - y_{t-1}$), **Backshift Operator ($B$)**. |
| **Series Decomposition** | Separates a series into trend, seasonal, and residual components for diagnostics or forecasting. | **Additive** ($T + S + R$), **Multiplicative** ($T \times S \times R$), **STL** (LOESS-based—*used here*), **Fourier Series** (*used in Prophet*). |
| **Forecasting Splits & Metrics** | Evaluates future predictions without leaking future data into past training windows. | **Chronological Split** (*final 90 days held out*), **Resampling** (hourly $\to$ daily mean), **RMSE / MAE / MAPE** (% error). |
