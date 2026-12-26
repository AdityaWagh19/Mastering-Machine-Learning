# 02-Regression: NYC Airbnb Rental Price Prediction

End-to-end linear, polynomial, and regularized regression benchmark on **New York City Airbnb Open Data** (`48,895` listings).

---

## 1. Dataset Card

| Property | Detail |
| :--- | :--- |
| **Source** | Kaggle — [`dgomonov/new-york-city-airbnb-open-data`](https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data) |
| **Dimensions** | 48,895 rows × 16 columns (`AB_NYC_2019.csv`) |
| **Target** | `log1p(price)` (stabilizes heavy right skew in nightly USD rates) |
| **Engineered Features** | Haversine distance to Midtown Manhattan, `reviews_per_month` zero-imputation |

---

## 2. Theoretical Foundations

### 2.0 Overview
**Regression** is a supervised learning paradigm for predicting a continuous numerical target $y \in \mathbb{R}$ from input features $X \in \mathbb{R}^{n \times p}$ by estimating $y = f(X) + \varepsilon$, where $\varepsilon$ is irreducible noise. Models are evaluated on residual error metrics such as **RMSE** (penalizes large errors), **MAE** (robust median-like error), and **$R^2$** (fraction of target variance explained). Choosing among linear, polynomial, and regularized estimators centers on the **bias–variance trade-off**: balancing underfitting against overfitting to correlated predictors.

### 2.1 Log-Target Transformation (`log1p(price)`)
- **How it works:** Transforms $y \to \ln(1 + y)$ before training and inverts predictions via $\exp(\hat{y}) - 1$.
- **Advantages:** Compresses heavy right skew, stabilizes error variance (homoscedasticity), and ensures predicted prices never go negative after inversion.
- **Disadvantages:** Minimizing RMSE in log space optimizes relative/percentage errors rather than raw dollar errors; exponentiating slightly underestimates the mean on skewed targets (Jensen's inequality).
- **When to use:** Strictly positive, right-skewed targets such as prices, salaries, and counts.

### 2.2 Ordinary Least Squares (OLS)
- **How it works:** Fits a hyperplane $\hat{y} = X\beta$ by minimizing the residual sum of squares $\min_{\beta} \|y - X\beta\|_2^2$.
- **Advantages:** Closed-form solution, zero hyperparameters, fast, and coefficients are directly interpretable.
- **Disadvantages:** Cannot capture nonlinear curves or feature interactions; sensitive to outliers and collinearity.
- **When to use:** Strong baseline when relationships are roughly additive and linear.

### 2.3 Polynomial Regression (Degree 2)
- **How it works:** Expands features into squared and pairwise interaction terms ($x_i^2, x_i x_j$), then fits linear regression in that expanded space.
- **Advantages:** Captures curved spatial and availability effects without leaving linear model tooling.
- **Disadvantages:** Feature count grows quadratically ($O(p^2)$), introducing severe **multicollinearity** and high variance (overfitting) without regularization.
- **When to use:** Low-to-moderate feature counts where domain interactions matter—paired with regularization.

### 2.4 Ridge Regression ($L_2$ Regularization)
- **How it works:** Adds a squared weight penalty $\alpha \|\beta\|_2^2$ to the OLS objective, shrinking correlated coefficients smoothly toward zero.
- **Advantages:** Eliminates variance explosion from multicollinearity; closed-form solution; keeps all features.
- **Disadvantages:** Does not perform feature selection (coefficients approach zero but rarely hit exact zero); requires feature scaling.
- **When to use:** Many correlated predictors (like degree-2 polynomial expansions) where most features contribute small signal.

### 2.5 Lasso Regression ($L_1$ Regularization)
- **How it works:** Adds an absolute weight penalty $\alpha \|\beta\|_1$, whose diamond-shaped constraint drives weak coefficients to **exact zero**.
- **Advantages:** Automatic feature selection producing sparse, interpretable models.
- **Disadvantages:** When two features are highly correlated, Lasso arbitrarily picks one and zeros the other; no closed-form solution.
- **When to use:** High-dimensional feature spaces where you expect only a subset of features to matter.

### 2.6 Elastic Net ($L_1 + L_2$)
- **How it works:** Combines both penalties:
  $$\min_{\beta} \|y - X\beta\|_2^2 + \alpha \rho \|\beta\|_1 + \frac{\alpha(1-\rho)}{2}\|\beta\|_2^2$$
- **Advantages:** Achieves Lasso's sparsity while keeping Ridge's grouping stability on correlated features.
- **Disadvantages:** Adds a second hyperparameter (`l1_ratio` $\rho$) alongside $\alpha$, increasing tuning time.
- **When to use:** Polynomial or wide tabular datasets with both irrelevant features and correlated feature groups.

---

## 3. Pipeline Architecture

```mermaid
flowchart LR
    A["Raw Listings"] --> B["Log-Target Transform"]
    B --> C["Holdout Split"]
    C --> D["Polynomial & Spatial Features"]
    D --> E["Regularized Estimators"]
    E --> F["RMSE & Residual Analysis"]
```

---

## 4. Inputs & Outputs

| Submodel / Method | Input Type | Features / Data Used | Output Type | What Is Produced |
| :--- | :--- | :--- | :--- | :--- |
| **Linear Regression (OLS)** | Independent numeric & One-Hot categoricals | Latitude, longitude, Haversine distance, borough, room type, min nights, reviews, availability | Continuous scalar (`log1p(price)`) | Linear baseline price prediction converted back to USD |
| **Polynomial Regression (Deg 2)** | Degree-2 expanded numeric features + One-Hot categoricals | Original features + squared & pairwise interaction terms | Continuous scalar (`log1p(price)`) | Nonlinear price curve (prone to collinearity variance) |
| **Ridge Regression ($L_2$)** | Degree-2 standardized features + One-Hot categoricals | Same expanded features with $L_2$ penalty ($\alpha$ tuned via CV) | Continuous scalar (`log1p(price)`) | Stabilized price predictions with shrunk correlated weights |
| **Lasso Regression ($L_1$)** | Degree-2 standardized features + One-Hot categoricals | Same expanded features with $L_1$ penalty ($\alpha$ tuned via CV) | Continuous scalar (`log1p(price)`) | Sparse model zeroing out weak polynomial interactions |
| **Elastic Net ($L_1 + L_2$)** | Degree-2 standardized features + One-Hot categoricals | Same expanded features with combined $L_1/L_2$ (`l1_ratio` via CV) | Continuous scalar (`log1p(price)`) | Balanced sparse + stable price prediction (`best_regression_pipeline.joblib`) |

**Key Design Choices:**
- **Haversine Distance vs. Euclidean / Manhattan Coordinate Distance:** Raw `(latitude, longitude)` degrees are not uniform in kilometers (1° longitude shrinks as latitude moves away from the equator), and Euclidean/Manhattan on raw coordinates ignores Earth's curvature. Haversine computes true great-circle distance (km) from Midtown Manhattan. *(Manhattan distance can approximate NYC street grids locally, but Haversine is exact across boroughs).*
- **`log1p(price)` vs. Raw `price`:** Compresses heavy right skew in nightly rates so luxury outliers do not dominate squared-error loss.

---

## 5. Setup & Execution

Open [walkthrough.ipynb](./walkthrough.ipynb) in Jupyter or Google Colab and run all cells top-to-bottom.
---

## 6. Key Terms & Concepts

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
      <td rowspan="3"><strong>Distance Metrics</strong></td>
      <td><strong>Euclidean</strong> (L₂)</td>
      <td>Straight-line distance in flat space; distorts lat/lon degrees over Earth's surface.</td>
    </tr>
    <tr>
      <td><strong>Manhattan</strong> (L₁)</td>
      <td>Grid-aligned sum of absolute differences; approximates city blocks locally.</td>
    </tr>
    <tr>
      <td><strong>Haversine</strong> <em>(used)</em></td>
      <td>Great-circle distance in km on a sphere; accurate across NYC boroughs from Midtown.</td>
    </tr>
    <tr>
      <td rowspan="2"><strong>Target Transformations</strong></td>
      <td><strong><code>log1p</code></strong> <em>(used)</em></td>
      <td>Computes ln(1 + y); compresses right-skewed prices and stabilizes variance.</td>
    </tr>
    <tr>
      <td><strong>Box-Cox / Yeo-Johnson</strong></td>
      <td>Power transforms that normalize skewed targets (Box-Cox requires y &gt; 0).</td>
    </tr>
    <tr>
      <td><strong>Regularization Penalties</strong></td>
      <td><strong>Elastic Net</strong> (L₁ + L₂)</td>
      <td>Blends both penalties to combine sparsity with collinearity stability.</td>
    </tr>
    <tr>
      <td rowspan="3"><strong>Regression Metrics</strong></td>
      <td><strong>MSE / RMSE</strong></td>
      <td>Penalizes large residual errors quadratically; RMSE is in target units.</td>
    </tr>
    <tr>
      <td><strong>MAE</strong></td>
      <td>Average absolute error; less sensitive to extreme price outliers than RMSE.</td>
    </tr>
    <tr>
      <td><strong>R² (Coeff. of Determination)</strong></td>
      <td>Fraction of target variance explained by the model (1 = perfect, 0 = mean baseline).</td>
    </tr>
    <tr>
      <td rowspan="2"><strong>Data Pathologies</strong></td>
      <td><strong>Multicollinearity</strong></td>
      <td>High correlation among predictors (e.g., polynomial terms), inflating coefficient variance.</td>
    </tr>
    <tr>
      <td><strong>Heteroscedasticity</strong></td>
      <td>Non-constant error variance across target levels; reduced by <code>log1p</code>.</td>
    </tr>
    <tr>
      <td><strong>Cross-Validation</strong></td>
      <td><strong>k-Fold / Built-in CV</strong> <em>(used)</em></td>
      <td>Tunes α and <code>l1_ratio</code> (<code>RidgeCV</code>, <code>LassoCV</code>, <code>ElasticNetCV</code>) on training folds only.</td>
    </tr>
  </tbody>
</table>

---

## 7. Experimental Results

Executed end-to-end on `AB_NYC_2019.csv` (`48,895 × 16` raw rows, `02-Regression/walkthrough.ipynb`):

| Model | RMSE (log) | MAE (log) | R² (log) | RMSE (USD) |
| :--- | :---: | :---: | :---: | :---: |
| **Linear (OLS)** | 0.4535 | 0.3412 | 0.5383 | **97.50** |
| **Polynomial (Deg 2)** | **0.4392** | **0.3272** | **0.5671** | 343.75 |
| **Ridge (L2)** | 0.4393 | 0.3273 | 0.5669 | 347.18 |
| **Lasso (L1)** | 0.4402 | 0.3282 | 0.5652 | 279.28 |
| **ElasticNet (L1 + L2)** | 0.4402 | 0.3282 | 0.5651 | 276.62 |

- **Key Takeaway:** Degree-2 polynomial & regularized models improve log-space fit (`R²` rises from `0.5383` to `0.5671`), while `Lasso`/`ElasticNet` dampens extreme tail predictions when exponentiated back to USD (`rmse_usd` drops from `$343.75` to `$276.62`).

### Diagnostic Visualizations

| Plot / Visual | Why We Used It | How to Interpret It | Key Takeaway |
| :--- | :--- | :--- | :--- |
| **Histograms** — Raw vs. `log1p(price)` (`01_eda.png`) | Checks if nightly prices are skewed and whether taking `log1p` fixes it. | Look at the tail shape: a long right tail hurts linear regression; a bell-like shape is easier to fit. | Raw prices have a long tail up to \$1,000, while `log1p(price)` forms a clean, symmetric curve. |
| **Boxplot** — Price by Borough (`01_eda.png`) | Compares typical prices and spread across NYC's 5 boroughs. | Higher median line = pricier borough; taller box = wider price spread; dots = luxury outliers. | Manhattan is clearly the highest, proving location is a primary driver. |
| **Grouped Bar Chart** — Model Metrics (`02_eval.png`) | Compares `RMSE`, `MAE`, and `R²` side-by-side across all 5 models. | Lower `RMSE`/`MAE` bars and higher `R²` bars indicate better fit. | Polynomial (Deg 2) and regularized models outperform plain OLS in log-space. |
| **Actual vs. Predicted Scatter** (`02_eval.png`) | Checks if predictions match true prices evenly across cheap and expensive listings. | Each dot is a listing; dots tight around the red dashed diagonal (`y = x`) mean accurate predictions. | Most predictions cluster around the diagonal with slightly wider spread at extreme prices. |

![EDA Diagnostics](./outputs/01_eda.png)
![Evaluation Diagnostics](./outputs/02_eval.png)
