# 09-Time-Series: US Power Grid Load Forecasting

Forecasts 90-day daily electricity load (`PJME_MW`) on **PJM Interconnection** energy data using a strict chronological holdout. Compares **ARIMA(2,1,2)**, **SARIMA(1,1,1)(1,1,1,7)**, and **Prophet**. **Headline result:** `Prophet` cuts forecast error by more than half (`MAPE = 8.22%`, `RMSE = 3407.14 MW`) vs. `ARIMA` (`16.94%`).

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

### 2.4 Forecasting Diagnostics & Multi-Seasonality Limits
- **ACF / PACF Diagnostics:** Autocorrelation (ACF) guides the **MA ($q$)** order, while Partial Autocorrelation (PACF) guides the **AR ($p$)** order on a stationary differenced series.
- **Rolling Cross-Validation (TimeSeriesSplit):** In production, a single 90-day holdout is replaced by expanding- or sliding-window backtesting across multiple seasons to avoid overfitting to one quarter's weather.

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

## 5. Complexity & Model Assumptions

| Forecaster | Train Time | Forecast Cost | Key Assumption | Multi-Seasonality? |
| :--- | :---: | :---: | :--- | :---: |
| **ARIMA(2,1,2)** | Fast (MLE Kalman) | $O(H)$ | Weak stationarity after differencing; no seasonality | No |
| **SARIMA`(1,1,1)(1,1,1,7)`** | Moderate (state-space) | $O(H)$ | Single fixed seasonal period ($s=7$) | No (1 period) |
| **Prophet** | Moderate (Stan MAP) | $O(H)$ | Smooth trend + additive Fourier seasonality | **Yes** (weekly + yearly) |

---

## 6. Experimental Results & Diagnostic Visualizations

Executed end-to-end on `PJME_hourly.csv` (resampled daily from `2014-01-01`, 90-day chronological holdout, `09-Time-Series/walkthrough.ipynb`):

| Forecaster | RMSE (MW) | MAE (MW) | MAPE (%) |
| :--- | :---: | :---: | :---: |
| **ARIMA(2,1,2)** | 7734.32 | 6110.58 | 16.94% |
| **SARIMA(1,1,1)(1,1,1,7)** | 9397.27 | 7657.67 | 21.47% |
| **Prophet** | **3407.14** | **2692.26** | **8.22%** |

- **Key Takeaway:** `Prophet` cuts 90-day forecast error by more than half (`MAPE = 8.22%` vs. `16.94%` for ARIMA) because its Fourier terms capture both weekly and annual seasonal demand peaks simultaneously.

### Why Did X Happen?
- **Why did `SARIMA(1,1,1)(1,1,1,7)` (`MAPE = 21.47%`) score *worse* than plain `ARIMA` (`16.94%`) while `Prophet` halved error (`8.22%`)?** Over a **90-day (3-month) horizon**, the dominant driver of US grid load is **annual weather seasonality** (summer A/C peaks vs. spring/fall troughs). `SARIMA` only had `s=7` (weekly), so carrying a fixed seasonal difference forward 90 days amplified drift instead of tracking the seasonal turn, whereas `Prophet`'s yearly Fourier terms followed the curve directly.

### Diagnostic Visualizations

| Plot / Visual | Why We Used It | How to Interpret It | Key Takeaway |
| :--- | :--- | :--- | :--- |
| **STL Decomposition** (`01_eda.png`) | Breaks raw electricity demand into Trend, 7-day Seasonal, and Noise panels. | Top = raw MW; middle panels = smooth trend & repeating weekly wave; bottom = leftover noise. | Confirms strong repeating weekly cycles and seasonal swings. |
| **Forecast Line Plot** (`02_eval.png`) | Overlays 90-day predictions from `ARIMA`, `SARIMA`, and `Prophet` against actual MW. | Lines tracking the black `Actual` curve closely (especially peaks and dips) are more accurate. | `Prophet` (`MAPE = 8.22%`) follows the actual load curve closely, while `ARIMA` flattens out. |

![EDA Diagnostics](./outputs/01_eda.png)
![Evaluation Diagnostics](./outputs/02_eval.png)

---

## 7. Hyperparameter Guide, Limitations & Production Notes

| Knob | What Raising It Does | Effect on Forecast |
| :--- | :--- | :--- |
| **`d` / `D` (ARIMA/SARIMA)** | Stronger differencing | Removes trend/seasonality; over-differencing inflates variance |
| **`changepoint_prior_scale` (Prophet)** | More flexible trend shifts | Tighter fit to history, wider uncertainty over 90 days |
| **`seasonality_mode` (Prophet)** | `additive` vs. `multiplicative` | Multiplicative scales seasonal swings with trend magnitude |

- **Limitations & Next Steps:** Univariate only—adding **temperature** (exogenous regressor in `SARIMAX` / Prophet `add_regressor`) and US **holidays** dramatically improves peak-load accuracy. Backtest with `TimeSeriesSplit`.

---

## 8. Interview / Viva Q&A

1. **Why can't you use random `train_test_split` on time-series data?**
   Observations are autocorrelated; random splits leak future values into training, producing artificially low error that fails in real forecasting.
2. **What does the ADF test check?**
   It tests the null hypothesis that a series has a unit root (is non-stationary). A small p-value (< 0.05) rejects non-stationarity.
3. **Why did `Prophet` outperform both `ARIMA` and `SARIMA` over 90 days?**
   Prophet simultaneously models **weekly and yearly** seasonalities via Fourier terms, while `SARIMA` only captured `s=7` days.
4. **How would you improve this forecast in production?**
   Add weather/temperature as an exogenous feature, add US holiday calendars, and evaluate using rolling `TimeSeriesSplit`.

### General Topic Interview Questions

1. **What does stationarity mean, and why does ARIMA require it?**
   Constant mean, variance, and lag-dependent autocovariance over time. ARIMA relies on stable statistical properties to extrapolate past lags into the future.
2. **How do ACF and PACF plots guide ARIMA$(p, d, q)$?**
   On a stationary series, **PACF** sharp cutoff suggests the AR order ($p$), while **ACF** sharp cutoff suggests the MA order ($q$).
3. **When would you choose Prophet over SARIMA (and vice versa)?**
   Choose **Prophet** for business series with multiple seasonalities, missing timestamps, holidays, and trend changepoints. Choose **SARIMA** for short, clean series with strong internal autocorrelation and one clear period.
4. **How do you test for stationarity statistically?**
   Use the **Augmented Dickey–Fuller (ADF)** test ($H_0$: non-stationary / unit root) or **KPSS** ($H_0$: stationary) alongside rolling mean/std plots.

---

## 9. Key Terms & Concepts

<table>
  <thead>
    <tr>
      <th>Concept</th>
      <th>Subtype / Variant</th>
      <th>Description &amp; Usage</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="3"><strong>Time-Series Components</strong></td>
      <td><strong>Trend</strong></td>
      <td>Long-term upward or downward drift in electricity load.</td>
    </tr>
    <tr>
      <td><strong>Seasonality</strong></td>
      <td>Fixed-period repeating cycles (7-day weekly, 365-day yearly).</td>
    </tr>
    <tr>
      <td><strong>Cyclicality & Remainder</strong></td>
      <td>Multi-year economic swings (non-fixed period) and irregular random noise.</td>
    </tr>
    <tr>
      <td rowspan="3"><strong>Stationarity Tools</strong></td>
      <td><strong>Strict vs. Weak Stationarity</strong></td>
      <td>Weak requires constant mean, variance, and lag-dependent autocovariance.</td>
    </tr>
    <tr>
      <td><strong>ADF Unit-Root Test</strong> <em>(used)</em></td>
      <td>Statistical hypothesis test checking whether differencing is needed.</td>
    </tr>
    <tr>
      <td><strong>Differencing (d) & Backshift (B)</strong></td>
      <td>Computes yₜ − yₜ₋₁ to remove trend (B yₜ = yₜ₋₁).</td>
    </tr>
    <tr>
      <td rowspan="3"><strong>Decomposition</strong></td>
      <td><strong>Additive vs. Multiplicative</strong></td>
      <td>Additive (T + S + R) fits constant seasonal amplitude; multiplicative (T × S × R) scales with trend.</td>
    </tr>
    <tr>
      <td><strong>STL Decomposition</strong> <em>(used)</em></td>
      <td>Robust LOESS-based decomposition for inspecting weekly seasonality.</td>
    </tr>
    <tr>
      <td><strong>Fourier Series</strong> <em>(Prophet)</em></td>
      <td>Sum of sines/cosines modeling multiple overlapping seasonalities smoothly.</td>
    </tr>
    <tr>
      <td rowspan="2"><strong>Evaluation & Splits</strong></td>
      <td><strong>Chronological Split</strong> <em>(used)</em></td>
      <td>Holds out the final 90 days strictly in time order (no random shuffling).</td>
    </tr>
    <tr>
      <td><strong>MAPE</strong></td>
      <td>Mean Absolute Percentage Error; scale-free % forecast error alongside RMSE/MAE.</td>
    </tr>
    <tr>
      <td><strong>Diagnostics</strong></td>
      <td><strong>ACF / PACF</strong></td>
      <td>Correlation plots vs. lags used to select MA (q) and AR (p) orders.</td>
    </tr>
    <tr>
      <td><strong>Validation</strong></td>
      <td><strong>TimeSeriesSplit</strong></td>
      <td>Expanding-window chronological cross-validation across multiple time horizons.</td>
    </tr>
  </tbody>
</table>

---

## 10. Setup & Execution

Open [walkthrough.ipynb](./walkthrough.ipynb) in Jupyter or Google Colab and run all cells top-to-bottom.
