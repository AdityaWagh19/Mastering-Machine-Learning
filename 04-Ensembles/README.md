# 04-Ensembles: Lending Club Credit Default Risk

End-to-end bagging and boosting benchmark on **Lending Club Loan Data** (80,000-loan stratified sample of `Fully Paid` vs `Charged Off`).

---

## 1. Dataset Card

| Property | Detail |
| :--- | :--- |
| **Source** | Kaggle â€” [`wordsforthewise/lending-club`](https://www.kaggle.com/datasets/wordsforthewise/lending-club) |
| **Target** | `loan_status` (`Charged Off` = 1, `Fully Paid` = 0) |
| **Features** | Origination-time borrower & credit attributes (`loan_amnt`, `int_rate`, `dti`, `fico_range_low`, `revol_util`, `grade`, `purpose`) |

---

## 2. Theoretical Foundations

Ensemble methods combine multiple weak or high-variance base learners to reduce generalization error:
- **Bagging & Random Forest (Variance Reduction):** Trains $B$ deep trees independently on bootstrap samples, sampling $m \approx \sqrt{p}$ candidate features at each split to decorrelate trees. Averaging $B$ trees with pairwise correlation $\rho$ reduces variance to $\rho\sigma^2 + \frac{1-\rho}{B}\sigma^2$.
- **AdaBoost (Adaptive Reweighting):** Trains shallow stumps sequentially, increasing weights on misclassified examples and weighting each learner by $\alpha_t = \frac{1}{2}\ln\frac{1 - \epsilon_t}{\epsilon_t}$ (stagewise additive modeling under exponential loss).
- **Gradient Boosting (Bias Reduction):** Fits each new tree $h_t(x)$ to the negative gradient (pseudo-residuals) of a differentiable loss:
  $$r_{it} = -\left[\frac{\partial L(y_i, F(x_i))}{\partial F(x_i)}\right]_{F = F_{t-1}}$$
- **XGBoost (Regularized Second-Order Boosting):** Approximates the objective via a second-order Taylor expansion using both gradients $g_i$ and Hessians $h_i$, with explicit tree complexity regularization $\Omega(f_t) = \gamma T + \frac{1}{2}\lambda \|w\|_2^2$:
  $$\mathcal{L}^{(t)} \approx \sum_{i=1}^n \left[g_i f_t(x_i) + \frac{1}{2} h_i f_t^2(x_i)\right] + \Omega(f_t)$$

---

## 3. Pipeline Architecture

```mermaid
flowchart LR
    A["accepted_2007_to_2018Q4.csv.gz"] --> B["Stratified 80k Sample (Origination Features)"]
    B --> C["80/20 Train-Test Split"]
    C --> D["Parse term/emp_length + Median Imputer + OrdinalEncoder"]
    D --> E["Random Forest | AdaBoost | GBM | XGBoost"]
    E --> F["PR Curves, PR-AUC, ROC-AUC, Feature Importances"]
```

---

## 4. Setup & Execution

Open [walkthrough.ipynb](./walkthrough.ipynb) in Jupyter or Google Colab and run all cells top-to-bottom.
