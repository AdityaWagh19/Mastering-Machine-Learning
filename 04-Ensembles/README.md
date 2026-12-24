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

## 4. Setup & Execution

Open [walkthrough.ipynb](./walkthrough.ipynb) in Jupyter or Google Colab and run all cells top-to-bottom.
