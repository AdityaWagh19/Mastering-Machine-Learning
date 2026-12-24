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

Unlike tabular data, time-series observations are **ordered and autocorrelated**—today's electricity demand depends on yesterday's demand, the day of the week, and the season. Random train/test splits would leak future values into the past, so we always use a **chronological split**.

### 2.1 Stationarity & STL Decomposition
A series is **stationary** if its mean, variance, and autocorrelation do not drift over time. We check this with the **Augmented Dickey–Fuller (ADF)** test and inspect **STL Decomposition**, which splits the series into:
$$\text{Data} = \text{Trend} + \text{Seasonality} + \text{Remainder}$$

### 2.2 ARIMA$(p, d, q)$
ARIMA models a series after taking $d$ differences ($y_t - y_{t-1}$) to remove trend:
- **AR ($p$):** Uses the past $p$ values to predict the current value.
- **I ($d$):** Number of differencing steps needed for stationarity.
- **MA ($q$):** Uses the past $q$ forecast errors (shocks) to correct the current prediction.
Because standard ARIMA has no seasonal memory, it tends to flatten out over multi-week horizons.

### 2.3 SARIMA$(p, d, q)(P, D, Q)_s$
**Seasonal ARIMA** adds seasonal AR, differencing, and MA terms at period $s = 7$ days, allowing the model to explicitly remember that weekends have lower commercial power demand than weekdays.

### 2.4 Prophet (Additive Decomposition)
**Prophet** treats forecasting as a curve-fitting problem using a Generalized Additive Model:
$$y(t) = g(t) + s(t) + h(t) + \varepsilon_t$$
where $g(t)$ models piecewise-linear growth, $s(t)$ uses smooth Fourier sine/cosine terms to capture **multiple seasonalities at once** (weekly + yearly summer/winter peaks), and $h(t)$ accounts for holidays.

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
