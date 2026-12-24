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

A single decision tree is a low-bias, high-variance learner: small changes in the training data can produce a completely different tree. **Ensemble methods** combine many base trees so their errors cancel out—either by averaging independent trees (**bagging**) or by iteratively correcting mistakes (**boosting**).

### 2.1 Bagging & Random Forest (Variance Reduction)
**Bootstrap Aggregating (Bagging)** trains $B$ deep trees on random resamples of the data and averages their predictions. **Random Forest** goes one step further: at each split, it only considers a random subset of $m \approx \sqrt{p}$ features. This prevents one dominant feature (like `int_rate`) from making every tree look identical, **decorrelating** the trees so averaging dramatically cuts variance without increasing bias.

### 2.2 AdaBoost (Adaptive Reweighting)
Unlike Random Forest's parallel trees, **AdaBoost** builds trees sequentially. After each shallow tree (stump), it increases the sample weights of misclassified borrowers so the next tree focuses harder on difficult cases. Final predictions are a weighted vote where more accurate trees receive higher weight $\alpha_t = \frac{1}{2}\ln\frac{1 - \epsilon_t}{\epsilon_t}$.

### 2.3 Gradient Boosting (Residual Fitting / Bias Reduction)
**Gradient Boosting Machines (GBM)** frame boosting as numerical optimization in function space. Instead of reweighting rows, each new tree $h_t(x)$ is trained to predict the **negative gradient** (pseudo-residuals) of the loss function left behind by the current ensemble:
$$r_{it} = -\left[\frac{\partial L(y_i, F(x_i))}{\partial F(x_i)}\right]_{F = F_{t-1}}$$
A small `learning_rate` ($\eta$) shrinks each tree's contribution so the ensemble converges smoothly without overfitting.

### 2.4 XGBoost (Regularized Second-Order Boosting)
**XGBoost** improves upon standard GBM in three key ways:
1. Uses both first-order gradients ($g_i$) and second-order curvature ($h_i$) via a Taylor approximation for faster, more accurate splits.
2. Adds explicit regularization $\Omega(f_t) = \gamma T + \frac{1}{2}\lambda \|w\|_2^2$ on the number of leaves $T$ and leaf weights $w$.
3. Learns optimal default split directions for missing values automatically and supports `scale_pos_weight` for imbalanced credit default data.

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
