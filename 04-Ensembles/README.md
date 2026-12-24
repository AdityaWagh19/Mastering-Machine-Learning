# 04-Ensembles: Lending Club Credit Default Risk

End-to-end bagging and boosting benchmark on **Lending Club Loan Data** (80,000-loan stratified sample of `Fully Paid` vs `Charged Off`).

---

## 1. Dataset Card

| Property | Detail |
| :--- | :--- |
| **Source** | Kaggle — [`wordsforthewise/lending-club`](https://www.kaggle.com/datasets/wordsforthewise/lending-club) |
| **Target** | `loan_status` (`Charged Off` = 1, `Fully Paid` = 0) |
| **Features** | Origination-time borrower & credit attributes (`loan_amnt`, `int_rate`, `dti`, `fico_range_low`, `revol_util`, `grade`, `purpose`) |

---

## 2. Theoretical Foundations

### 2.0 Overview
**Ensemble learning** combines multiple base models (typically decision trees) into a single predictor that achieves lower generalization error than any individual tree. Because single trees have low bias but high variance, ensembles improve accuracy through two complementary mechanisms: **bagging** (training trees in parallel on bootstrap samples to average out variance) and **boosting** (training trees sequentially so each new tree corrects the errors of the previous ensemble to reduce bias).

### 2.1 Random Forest (Bagging + Feature Subsampling)
- **How it works:** Trains $B$ deep decision trees independently on bootstrap resamples, restricting each split to a random subset of $m \approx \sqrt{p}$ features so dominant predictors don't make every tree identical. Predictions are averaged.
- **Advantages:** Dramatically reduces variance without increasing bias, handles missing/unscaled tabular features well, naturally parallelizable, and hard to overfit.
- **Disadvantages:** Large model size on disk, slower inference than a single tree, and weaker on subtle sequential residual patterns than boosting.
- **When to use:** Strong, low-maintenance tabular baseline with minimal hyperparameter tuning.

### 2.2 AdaBoost (Adaptive Boosting)
- **How it works:** Trains shallow trees (stumps) sequentially, increasing weights on misclassified borrowers after each round and combining learners by accuracy weight $\alpha_t = \frac{1}{2}\ln\frac{1 - \epsilon_t}{\epsilon_t}$.
- **Advantages:** Simple, converts very weak learners into a strong classifier, low memory footprint.
- **Disadvantages:** Sensitive to noisy labels and outliers (which receive exponentially growing weights); largely superseded by Gradient Boosting.
- **When to use:** Clean datasets with low label noise and simple interaction structure.

### 2.3 Gradient Boosting (GBM)
- **How it works:** Fits each new shallow tree sequentially to the **negative gradient** (pseudo-residuals) of the loss function:
  $$r_{it} = -\left[\frac{\partial L(y_i, F(x_i))}{\partial F(x_i)}\right]_{F = F_{t-1}}$$
  shrunk by a small `learning_rate` ($\eta$).
- **Advantages:** Directly reduces bias and captures complex nonlinear feature interactions; supports custom differentiable loss functions.
- **Disadvantages:** Sequential training is slower than Random Forest; sensitive to `learning_rate`, `max_depth`, and `n_estimators` (can overfit if too deep/numerous).
- **When to use:** Medium-sized tabular datasets where accuracy matters more than training speed.

### 2.4 XGBoost (Regularized Second-Order Boosting)
- **How it works:** Uses both first-order gradients ($g_i$) and second-order Hessians ($h_i$) to find optimal splits, while penalizing leaf count $T$ and leaf weights $w$ via $\Omega(f_t) = \gamma T + \frac{1}{2}\lambda \|w\|_2^2$.
- **Advantages:** Histogram-accelerated and parallelized split finding, built-in $L_1/L_2$ tree regularization, native missing-value routing, and `scale_pos_weight` for imbalanced targets.
- **Disadvantages:** More hyperparameters to tune; can overfit small datasets if regularization is too weak.
- **When to use:** Industry standard for large-scale, messy, imbalanced tabular classification and regression.

---

## 3. Pipeline Architecture

```mermaid
flowchart LR
    A["Loan Records"] --> B["Stratified Sampling & Split"]
    B --> C["Imputation & Encoding"]
    C --> D["Bagging vs. Boosting"]
    D --> E["PR-AUC & Feature Attribution"]
```

---

## 4. Inputs & Outputs

| Submodel / Ensemble | Input Type | Features / Data Used | Output Type | What Is Produced |
| :--- | :--- | :--- | :--- | :--- |
| **Random Forest** | Median-imputed numeric + Ordinal-encoded categoricals | 18 origination features (`loan_amnt`, `int_rate`, `dti`, `fico_range_low`, `term_months`, `emp_years`, `grade`, etc.) | Binary label (`0/1`) + tree-averaged probability | Parallel variance-reduced default risk score (`class_weight='balanced'`) |
| **AdaBoost** | Same imputed & ordinal-encoded matrix | Same origination features with adaptive sample reweighting | Binary label (`0/1`) + weighted vote | Sequential stump-based default classifier |
| **Gradient Boosting (GBM)** | Same imputed & ordinal-encoded matrix | Same origination features; trees fit negative log-loss gradients | Binary label (`0/1`) + additive probability | Bias-reduced sequential default prediction |
| **XGBoost** | Same imputed & ordinal-encoded matrix | Same features + `scale_pos_weight` & $L_1/L_2$ leaf regularization | Binary label (`0/1`) + regularized probability | Fast, regularized default risk score + feature importances |

**Key Design Choices:**
- **OrdinalEncoder vs. One-Hot Encoding:** Tree ensembles split on thresholds and handle compact integer-coded categories (`grade`, `purpose`) efficiently without blowing up dimensionality.
- **Origination-Time Features Only:** Post-origination columns (e.g., `total_pymnt`, `recoveries`) are excluded to prevent target leakage.

---

## 5. Setup & Execution

Open [walkthrough.ipynb](./walkthrough.ipynb) in Jupyter or Google Colab and run all cells top-to-bottom.
---

## 6. Key Terms & Concepts

| Concept | What It Is & Why It's Used | Common Types / Choice Used Here |
| :--- | :--- | :--- |
| **Ensemble Paradigms** | Combines multiple base models to achieve lower error than any single learner. | **Bagging** (parallel bootstrap averaging—*Random Forest*), **Boosting** (sequential error correction—*AdaBoost, GBM, XGBoost*), **Stacking** (meta-learner). |
| **Tree Categorical Encoding** | Converts string categories into numbers compatible with tree splits without exploding feature count. | **One-Hot** (many sparse columns), **Frequency**, **Ordinal** (integer codes—*used here for compact tree splits*). |
| **Boosting Loss & Gradients** | Defines how sequential trees measure and correct errors from prior iterations. | **Exponential Loss** (AdaBoost), **Pseudo-Residuals** (1st-order negative gradients in GBM), **Hessian** (2nd-order curvature in XGBoost). |
| **Regularization & Sampling Controls** | Prevents boosted trees from memorizing training noise or overfitting majority classes. | **Shrinkage (`learning_rate`)**, **Row/Column Subsampling** (`subsample`, `colsample_bytree`), **Class Weighting** (`scale_pos_weight`—*used here*). |
