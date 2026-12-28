# 02-Regression: NYC Airbnb Rental Price Prediction

Predicts nightly NYC Airbnb rental prices across `48,895` listings using engineered spatial features (Haversine distance to Midtown). Compares **OLS**, **Polynomial (Deg 2)**, **Ridge ($L_2$)**, **Lasso ($L_1$)**, and **Elastic Net** on `log1p(price)`. **Headline result:** `Polynomial (Deg 2)` achieves the best log-space fit (`R² = 0.5671`), while `ElasticNet` dampens USD tail error vs. unregularized polynomial regression (`$276.62` vs. `$343.75`).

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

### 2.7 Optimization & Training Dynamics (Normal Equation vs. Gradient Descent)
- **Closed-Form (Normal Equation / Cholesky):** OLS and Ridge solve $\hat{\beta} = (X^T X + \alpha I)^{-1} X^T y$ directly in one shot—exact and fast when feature count $p$ is moderate.
- **Gradient Descent (Batch / SGD / Mini-batch):** When $p$ or $n$ is huge (or for non-smooth $L_1$ penalties like Lasso/Elastic Net), iterative optimization updates weights along the negative gradient: **Batch GD** (full dataset), **SGD** (1 sample, noisy but online-friendly), or **Mini-batch GD** (balanced GPU/vectorized speed).
- **Learning Curves & Early Stopping:** Plotting train vs. validation error across training size diagnoses **underfitting** (both curves high) vs. **overfitting** (large gap). In iterative solvers, **early stopping** halts training once validation error stops improving.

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

## 5. Complexity & Model Assumptions

| Method | Train Time | Inference Time | Space | Key Assumption | Optimum Guarantee |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **Linear (OLS)** | $O(np^2 + p^3)$ | $O(p)$ | $O(p)$ | Linearity, homoscedasticity, low collinearity | **Global** (convex) |
| **Polynomial (Deg 2)** | $O(n d^2 + d^3)$, $d \propto p^2$ | $O(p^2)$ | $O(p^2)$ | Smooth degree-2 interactions | **Global** (convex, high var) |
| **Ridge ($L_2$)** | $O(np^2 + p^3)$ | $O(p)$ | $O(p)$ | Scaled features; dense small effects | **Global** (strictly convex) |
| **Lasso ($L_1$)** | $O(n p t)$ (coord. descent) | $O(p_{\text{nz}})$ | $O(p)$ | Sparsity (few active features) | **Global** (convex) |
| **Elastic Net** | $O(n p t)$ (coord. descent) | $O(p_{\text{nz}})$ | $O(p)$ | Sparse + grouped correlated features | **Global** (convex) |

---

## 6. Experimental Results & Diagnostic Visualizations

Executed end-to-end on `AB_NYC_2019.csv` (`48,895 × 16` raw rows, `02-Regression/walkthrough.ipynb`):

| Model | RMSE (log) | MAE (log) | R² (log) | RMSE (USD) |
| :--- | :---: | :---: | :---: | :---: |
| **Linear (OLS)** | 0.4535 | 0.3412 | 0.5383 | **97.50** |
| **Polynomial (Deg 2)** | **0.4392** | **0.3272** | **0.5671** | 343.75 |
| **Ridge (L2)** | 0.4393 | 0.3273 | 0.5669 | 347.18 |
| **Lasso (L1)** | 0.4402 | 0.3282 | 0.5652 | 279.28 |
| **ElasticNet (L1 + L2)** | 0.4402 | 0.3282 | 0.5651 | 276.62 |

- **Key Takeaway:** Degree-2 polynomial & regularized models improve log-space fit (`R²` rises from `0.5383` to `0.5671`), while `Lasso`/`ElasticNet` dampens extreme tail predictions when exponentiated back to USD (`rmse_usd` drops from `$343.75` to `$276.62`).

### Why Did X Happen?
- **Why did `Polynomial (Deg 2)` win `RMSE (log)` (`0.4392`) yet jump to `$343.75` on `RMSE (USD)` while plain `OLS` got `$97.50`?** In `log1p` space, small positive over-predictions on a few extreme listings/extrapolated coordinate interactions get magnified **exponentially** by `expm1(pred)`. A single huge predicted price ruins squared dollar error (`RMSE_USD`), whereas `OLS` never extrapolates quadratically.
- **Why did `Lasso` and `ElasticNet` drop `RMSE (USD)` from `$343.75` down to `~$276.62`?** By zeroing out or shrinking unstable degree-2 cross-terms, $L_1/L_2$ regularization reins in wild extrapolations while keeping nearly identical `R² (log)` (`0.5651` vs. `0.5671`).

### Diagnostic Visualizations

| Plot / Visual | Why We Used It | How to Interpret It | Key Takeaway |
| :--- | :--- | :--- | :--- |
| **Histograms** — Raw vs. `log1p(price)` (`01_eda.png`) | Checks if nightly prices are skewed and whether taking `log1p` fixes it. | Look at the tail shape: a long right tail hurts linear regression; a bell-like shape is easier to fit. | Raw prices have a long tail up to \$1,000, while `log1p(price)` forms a clean, symmetric curve. |
| **Boxplot** — Price by Borough (`01_eda.png`) | Compares typical prices and spread across NYC's 5 boroughs. | Higher median line = pricier borough; taller box = wider price spread; dots = luxury outliers. | Manhattan is clearly the highest, proving location is a primary driver. |
| **Grouped Bar Chart** — Model Metrics (`02_eval.png`) | Compares `RMSE`, `MAE`, and `R²` side-by-side across all 5 models. | Lower `RMSE`/`MAE` bars and higher `R²` bars indicate better fit. | Polynomial (Deg 2) and regularized models outperform plain OLS in log-space. |
| **Actual vs. Predicted Scatter** (`02_eval.png`) | Checks if predictions match true prices evenly across cheap and expensive listings. | Each dot is a listing; dots tight around the red dashed diagonal (`y = x`) mean accurate predictions. | Most predictions cluster around the diagonal with slightly wider spread at extreme prices. |

![EDA Diagnostics](./outputs/01_eda.png)
![Evaluation Diagnostics](./outputs/02_eval.png)

---

## 7. Hyperparameter Guide, Limitations & Production Notes

| Knob | What Raising It Does | Bias–Variance Effect |
| :--- | :--- | :--- |
| **`degree` (PolynomialFeatures)** | Adds higher-order curves & interactions | Lower bias, **much higher variance** ($O(p^d)$) |
| **`alpha` (Ridge / Lasso / ElasticNet)** | Stronger coefficient shrinkage | Higher bias, lower variance |
| **`l1_ratio` (ElasticNet)** | Moves from pure Ridge (`0`) to pure Lasso (`1`) | More sparsity, less grouping stability |

- **Tuning & Alternatives:** `RidgeCV`, `LassoCV`, and `ElasticNetCV` auto-tune `alpha` efficiently on training folds. For non-smooth spatial pricing boundaries, **SVR (Support Vector Regression)** or gradient-boosted trees typically beat polynomial linear models.
- **Failure Modes:** Extrapolating polynomial terms to coordinates outside NYC or listings priced above `$1,000` (clipped from training) produces severe USD spikes.
- **Production Note:** Serve the `.joblib` pipeline with input range checks on `latitude`/`longitude`, clip predictions to business bounds before `expm1`, and monitor rolling `MAE (USD)` for market inflation drift.

---

## 8. Interview / Viva Q&A

1. **Why use Haversine distance instead of Euclidean on `(lat, lon)`?**
   Degrees of longitude shrink as latitude moves away from the equator, and flat Euclidean ignores Earth's curvature. Haversine computes accurate great-circle distance in km.
2. **Why does Lasso produce exact zeros while Ridge only shrinks weights?**
   The $L_1$ constraint ball has sharp corners along the coordinate axes where the elliptical MSE contours frequently touch first, setting coefficients identically to zero.
3. **Why did `RMSE (USD)` explode for `Polynomial (Deg 2)`?**
   Exponentiating (`expm1`) turns modest positive log-space extrapolation errors into huge dollar errors, heavily penalized by squared `RMSE`.
4. **Why must features be scaled before Ridge, Lasso, and Elastic Net?**
   The penalty applies uniformly to $\beta_j$; without scaling, large-magnitude features pay a much smaller effective penalty than small-magnitude features.
5. **When is SGD preferred over the Normal Equation?**
   When $p$ (feature count) or $n$ is too large to invert $X^T X$ in memory ($O(p^3)$), or when training online.

### General Topic Interview Questions

1. **Can Ridge, Lasso, or Elastic Net fix an *underfitting* model?**
   No. Underfitting means high bias (too simple); regularization adds penalty and *increases* bias, making it worse. Fix underfitting by reducing $\alpha$, adding features/polynomials, or using a more expressive model.
2. **What happens as the regularization parameter $\lambda$ ($\alpha$) goes to $0$ vs. $\infty$?**
   At $\lambda = 0$, it reduces to plain OLS. As $\lambda \to \infty$, all coefficients shrink toward `0` and the model simply predicts the target mean (severe underfitting).
3. **Explain Ridge vs. Lasso geometrically.**
   Ridge uses a smooth circular/hyperspherical $L_2$ constraint, so MSE contours rarely hit an axis. Lasso uses a diamond-shaped $L_1$ constraint with sharp corners on the axes, driving coefficients to **exact zero**.
4. **How do you choose the optimal $\lambda$ ($\alpha$) in practice?**
   Use $k$-fold cross-validation over a log-spaced grid (automated by `RidgeCV`, `LassoCV`, `ElasticNetCV`) and pick the value with lowest validation error.
5. **Why shouldn't you use raw Linear Regression for binary classification?**
   It can output values outside `[0, 1]`, is heavily pulled by extreme outliers, and violates constant-variance (homoscedasticity) assumptions.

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
      <td rowspan="3"><strong>Regularization Penalties</strong></td>
      <td><strong>L₁ (Lasso)</strong></td>
      <td>Adds α‖β‖₁; drives weak coefficients to exact zero (feature selection).</td>
    </tr>
    <tr>
      <td><strong>L₂ (Ridge)</strong></td>
      <td>Adds α‖β‖₂²; shrinks correlated weights smoothly without zeroing them.</td>
    </tr>
    <tr>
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
    <tr>
      <td><strong>Regularization Penalties</strong></td>
      <td><strong>L₁ (Lasso)</strong></td>
      <td>Adds α‖β‖₁; drives weak coefficients to exact zero (feature selection).</td>
    </tr>
    <tr>
      <td><strong>Regularization Penalties</strong></td>
      <td><strong>L₂ (Ridge)</strong></td>
      <td>Adds α‖β‖₂²; shrinks correlated weights smoothly without zeroing them.</td>
    </tr>
    <tr>
      <td><strong>Optimization</strong></td>
      <td><strong>Normal Equation vs. GD</strong></td>
      <td>Closed-form exact solve for small p vs. iterative Batch/SGD/Mini-batch updates for large scale.</td>
    </tr>
    <tr>
      <td><strong>Diagnostics</strong></td>
      <td><strong>Learning Curves</strong></td>
      <td>Plots train vs. val error across sample size to diagnose underfitting vs. overfitting.</td>
    </tr>
    <tr>
      <td><strong>SVM Extension</strong></td>
      <td><strong>SVR (Support Vector Regression)</strong></td>
      <td>Fits as many points as possible inside an ε-insensitive tube instead of separating classes.</td>
    </tr>
  </tbody>
</table>

---

## 10. Setup & Execution

Open [walkthrough.ipynb](./walkthrough.ipynb) in Jupyter or Google Colab and run all cells top-to-bottom.
