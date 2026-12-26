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
      <td rowspan="3"><strong>Ensemble Paradigms</strong></td>
      <td><strong>Bagging</strong> <em>(Random Forest)</em></td>
      <td>Trains trees in parallel on bootstrap samples and averages them to cut variance.</td>
    </tr>
    <tr>
      <td><strong>Boosting</strong> <em>(AdaBoost, GBM, XGBoost)</em></td>
      <td>Trains trees sequentially, each correcting prior errors to cut bias.</td>
    </tr>
    <tr>
      <td><strong>Stacking</strong></td>
      <td>Trains a meta-model on out-of-fold predictions of diverse base models.</td>
    </tr>
    <tr>
      <td rowspan="2"><strong>Tree Encoding</strong></td>
      <td><strong>One-Hot Encoding</strong></td>
      <td>Expands categories into many binary columns; can dilute tree split importance.</td>
    </tr>
    <tr>
      <td><strong>Ordinal Encoding</strong> <em>(used)</em></td>
      <td>Maps categories to compact integers; fast and effective for tree thresholds.</td>
    </tr>
    <tr>
      <td rowspan="3"><strong>Boosting Mechanics</strong></td>
      <td><strong>Exponential Loss</strong> <em>(AdaBoost)</em></td>
      <td>Heavily upweights misclassified rows; sensitive to noisy labels.</td>
    </tr>
    <tr>
      <td><strong>Pseudo-Residuals</strong> <em>(GBM)</em></td>
      <td>Negative loss gradients fit by each new regression tree.</td>
    </tr>
    <tr>
      <td><strong>Second-Order Hessian</strong> <em>(XGBoost)</em></td>
      <td>Curvature term used alongside gradients for faster, more accurate splits.</td>
    </tr>
    <tr>
      <td rowspan="3"><strong>Regularization Controls</strong></td>
      <td><strong>Shrinkage (<code>learning_rate</code>)</strong></td>
      <td>Scales each tree's contribution so boosting converges smoothly without overfitting.</td>
    </tr>
    <tr>
      <td><strong>Subsampling</strong></td>
      <td>Trains each tree on a random fraction of rows/columns (<code>subsample</code>, <code>colsample_bytree</code>).</td>
    </tr>
    <tr>
      <td><strong><code>scale_pos_weight</code></strong> <em>(used)</em></td>
      <td>Reweights positive-class gradients in XGBoost to handle loan default imbalance.</td>
    </tr>
  </tbody>
</table>

---

## 7. Experimental Results

Executed end-to-end on `accepted_2007_to_2018Q4.csv.gz` (80,000-loan stratified sample, `04-Ensembles/walkthrough.ipynb`):

| Ensemble | PR-AUC | ROC-AUC | F1 |
| :--- | :---: | :---: | :---: |
| **Random Forest** | 0.4189 | 0.7312 | 0.4454 |
| **AdaBoost** | 0.4132 | 0.7300 | 0.1476 |
| **Gradient Boosting** | 0.4195 | **0.7360** | 0.2104 |
| **XGBoost** | **0.4210** | 0.7351 | **0.4456** |

- **Key Takeaway:** `XGBoost` with `scale_pos_weight` achieves the highest `PR-AUC` (`0.4210`) and `F1` (`0.4456`), while `Gradient Boosting` edges ahead slightly on `ROC-AUC` (`0.7360`).

### Diagnostic Visualizations

| Plot / Visual | Why We Used It | How to Interpret It | Key Takeaway |
| :--- | :--- | :--- | :--- |
| **Boxplot** — Interest Rate vs. Status (`01_eda.png`) | Checks if defaulted loans (`Charged Off`) had higher interest rates upfront. | Compare the median line and middle 50% box between `Fully Paid` and `Charged Off`. | Charged-off loans clearly have higher median interest rates. |
| **Precision–Recall Curves** (`02_eval.png`) | Compares how accurately each ensemble catches defaults under class imbalance. | Higher curves (larger `AP`) mean better precision at the same recall level. | `XGBoost` (`AP = 0.421`) and `Gradient Boosting` (`0.420`) lead. |
| **Horizontal Bar Chart** — Top Features (`02_eval.png`) | Explains *which* borrower attributes drove `XGBoost`'s predictions. | Longer bars mean the model relied more heavily on that feature for splits. | `int_rate`, `term_months`, `grade`, and `dti` are the strongest risk signals. |

![EDA Diagnostics](./outputs/01_eda.png)
![Evaluation Diagnostics](./outputs/02_eval.png)
