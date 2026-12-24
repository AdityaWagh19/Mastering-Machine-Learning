# 09-Time-Series: US Power Grid Load Forecasting

End-to-end time-series forecasting comparing **ARIMA**, **SARIMA**, and **Prophet** on **Hourly Energy Consumption (PJM Interconnection â€” PJME)**.

---

## 1. Dataset Card

| Property | Detail |
| :--- | :--- |
| **Source** | Kaggle â€” [`robikscube/hourly-energy-consumption`](https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption) |
| **Series** | `PJME_hourly.csv` (resampled to daily mean MW) |
| **Split** | Chronological holdout (final 90 days as test horizonâ€”no random shuffling) |

---

## 2. Theoretical Foundations

- **Stationarity & ADF Test:** Classical linear time-series models require weak stationarity (constant mean, variance, and lag-dependent autocovariance). The **Augmented Dickey-Fuller (ADF)** test evaluates the null hypothesis of a unit root (non-stationarity).
- **ARIMA$(p, d, q)$:** Combines $d$-order differencing ($\Delta^d y_t$) with $p$ autoregressive (AR) lags and $q$ moving-average (MA) error terms:
  $$\Phi_p(B)(1 - B)^d y_t = \Theta_q(B)\varepsilon_t$$
- **SARIMA$(p, d, q)(P, D, Q)_s$:** Adds seasonal differencing and seasonal AR/MA polynomials at period $s = 7$ to capture recurring weekday vs. weekend electricity demand cycles.
- **Prophet (Generalized Additive Model):** Decomposes the series into trend, Fourier seasonality, and holiday components:
  $$y(t) = g(t) + s(t) + h(t) + \varepsilon_t$$
  where $s(t) = \sum_{n=1}^N \left(a_n \cos\frac{2\pi n t}{P} + b_n \sin\frac{2\pi n t}{P}\right)$ captures multiple overlapping seasonalities (weekly + yearly) simultaneously.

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
