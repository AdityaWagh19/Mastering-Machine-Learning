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

Regression models estimate a continuous target $y$ from input features $X$. While linear models are simple and interpretable, real-world pricing data introduces skew, nonlinearity, and correlated predictors.

### 2.1 Why Log-Transform Skewed Targets?
Nightly prices are strictly positive and heavily right-skewed: most listings are \$50–\$200, while luxury lofts reach \$1,000+. Fitting OLS directly on raw dollars causes large errors on expensive listings to dominate the squared-error loss. Predicting $y' = \ln(1 + y)$ compresses the tail, stabilizes error variance (homoscedasticity), and makes residuals approximately symmetric—meaning an error of $0.1$ in log space corresponds roughly to a 10% error regardless of price tier.

### 2.2 Ordinary Least Squares (OLS) & Polynomial Expansion
OLS chooses weights $\beta$ to minimize the sum of squared residuals:
$$\min_{\beta} \|y - X\beta\|_2^2$$
Real estate pricing is rarely purely linear (e.g., distance from Midtown matters differently in Manhattan vs. Queens). **Polynomial Feature Expansion** adds squared and interaction terms ($x_1^2, x_1 x_2, \dots$), allowing a linear model to fit curved relationships. However, expanding features increases model flexibility and introduces **multicollinearity** (highly correlated columns), which causes OLS weights to swing wildly and overfit to noise (**high variance**).

### 2.3 Regularization: Ridge, Lasso, and Elastic Net
Regularization adds a penalty on coefficient size to trade a small amount of bias for a large reduction in variance:
- **Ridge Regression ($L_2$ Penalty):** Adds $\alpha \sum_j \beta_j^2$. It shrinks correlated coefficients smoothly toward zero together, stabilizing estimates when features are collinear, though all features remain non-zero.
- **Lasso Regression ($L_1$ Penalty):** Adds $\alpha \sum_j |\beta_j|$. Because the $L_1$ penalty has sharp corners at zero, Lasso drives uninformative coefficients to **exact zero**, performing automatic feature selection.
- **Elastic Net ($L_1 + L_2$):**
  $$\min_{\beta} \|y - X\beta\|_2^2 + \alpha \rho \|\beta\|_1 + \frac{\alpha(1-\rho)}{2}\|\beta\|_2^2$$
  Combines Lasso's sparsity with Ridge's stability when groups of features are strongly correlated.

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
