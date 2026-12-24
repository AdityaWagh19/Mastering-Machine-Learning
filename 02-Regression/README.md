# 02-Regression: NYC Airbnb Rental Price Prediction

End-to-end linear, polynomial, and regularized regression benchmark on **New York City Airbnb Open Data** (`48,895` listings).

---

## 1. Dataset Card

| Property | Detail |
| :--- | :--- |
| **Source** | Kaggle â€” [`dgomonov/new-york-city-airbnb-open-data`](https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data) |
| **Dimensions** | 48,895 rows Ã— 16 columns (`AB_NYC_2019.csv`) |
| **Target** | `log1p(price)` (stabilizes heavy right skew in nightly USD rates) |
| **Engineered Features** | Haversine distance to Midtown Manhattan, `reviews_per_month` zero-imputation |

---

## 2. Theoretical Foundations

### 2.1 Target Transformation & Variance Stabilization
Nightly rental prices exhibit strong positive skewness and heteroscedasticity (error variance grows with price). Modeling $y' = \ln(1 + y)$ compresses the right tail, makes errors multiplicative in USD space, and aligns residuals closer to Gaussian assumptions.

### 2.2 Ordinary Least Squares (OLS) & Biasâ€“Variance Trade-off
OLS estimates $\hat{\beta}$ by minimizing the residual sum of squares:
$$\min_{\beta} \|y - X\beta\|_2^2 \implies \hat{\beta}_{\text{OLS}} = (X^T X)^{-1} X^T y$$
When features are expanded via **degree-$d$ Polynomial Features** $\phi_d(x)$ to capture nonlinear spatial/availability interactions, $X^T X$ becomes nearly singular (multicollinearity), causing $\text{Var}(\hat{\beta}_{\text{OLS}}) = \sigma^2 (X^T X)^{-1}$ to explode.

### 2.3 Regularization: Ridge ($L_2$), Lasso ($L_1$), and Elastic Net
Regularization constrains model complexity by adding a penalty $\lambda \Omega(\beta)$:
- **Ridge ($L_2$):** $\min_{\beta} \|y - X\beta\|_2^2 + \alpha \|\beta\|_2^2$. Shrinks correlated coefficients proportionally toward zero without setting them exactly to zero; admits closed-form solution $(X^T X + \alpha I)^{-1} X^T y$.
- **Lasso ($L_1$):** $\min_{\beta} \|y - X\beta\|_2^2 + \alpha \|\beta\|_1$. Because the $L_1$ ball has sharp corners along coordinate axes, Lasso induces **exact sparsity**, performing automatic feature selection.
- **Elastic Net ($L_1 + L_2$):**
  $$\min_{\beta} \|y - X\beta\|_2^2 + \alpha \rho \|\beta\|_1 + \frac{\alpha(1-\rho)}{2}\|\beta\|_2^2$$
  Combines Lasso's sparsity with Ridge's grouping stability when predictors are strongly correlated.

---

## 3. Pipeline Architecture

```mermaid
flowchart LR
    A["AB_NYC_2019.csv"] --> B["Filter Price (1..1000) + log1p(price)"]
    B --> C["80/20 Train-Test Split"]
    C --> D["Haversine Distance + StandardScaler + Poly(d=2) + OneHotEncoder"]
    D --> E["OLS | Poly | RidgeCV | LassoCV | ElasticNetCV"]
    E --> F["Evaluate Log & USD RMSE/MAE, R2 + Residual Plot"]
```

---

## 4. Setup & Execution

Open [walkthrough.ipynb](./walkthrough.ipynb) in Jupyter or Google Colab and run all cells top-to-bottom.
