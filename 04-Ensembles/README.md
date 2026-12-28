# 04-Ensembles: Lending Club Credit Default Risk

Benchmarks parallel bagging (**Random Forest**) against sequential boosting (**AdaBoost**, **Gradient Boosting**, **XGBoost**) on `80,000` Lending Club loans. Trained strictly on origination-time borrower features to prevent post-loan leakage. **Headline result:** `XGBoost` with `scale_pos_weight` achieves the highest `PR-AUC` (`0.4210`) and `F1` (`0.4456`).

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

### 2.5 Additional Ensemble Strategies (Voting, Pasting, OOB, Extra-Trees)
- **Voting Classifiers (Hard vs. Soft):** **Hard voting** picks the majority predicted class across diverse models; **soft voting** averages predicted class probabilities (usually stronger when models are well-calibrated).
- **Bagging vs. Pasting:** **Bagging** samples with replacement (bootstrap); **pasting** samples *without* replacement. Bagging leaves ~37% of rows unsampled per tree, enabling free **Out-of-Bag (OOB) evaluation** without a separate validation split.
- **Extra-Trees (Extremely Randomized Trees):** Goes beyond Random Forest by picking random split thresholds instead of searching for the optimal threshold—trading slightly higher bias for lower variance and much faster training.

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

## 5. Complexity & Model Assumptions

| Ensemble | Train Time | Inference Time | Space | Key Assumption | Optimum Guarantee |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **Random Forest** | $O(B \cdot n \sqrt{p} \log n)$ | $O(B \cdot \text{depth})$ | High (deep trees) | Errors across trees are decorrelated | Greedy trees |
| **AdaBoost** | $O(B \cdot n p)$ (stumps) | $O(B)$ | Low | Low label noise (weak learner holds) | Stagewise convex (exp loss) |
| **Gradient Boosting** | $O(B \cdot n p \cdot \text{depth})$ | $O(B \cdot \text{depth})$ | Medium | Differentiable loss; tuned shrinkage | Stagewise functional GD |
| **XGBoost** | $O(B \cdot n p_{\text{hist}})$ | $O(B \cdot \text{depth})$ | Medium | Regularized additive shallow trees | Regularized 2nd-order greedy |

---

## 6. Experimental Results & Diagnostic Visualizations

Executed end-to-end on `accepted_2007_to_2018Q4.csv.gz` (80,000-loan stratified sample, `04-Ensembles/walkthrough.ipynb`):

| Ensemble | PR-AUC | ROC-AUC | F1 |
| :--- | :---: | :---: | :---: |
| **Random Forest** | 0.4189 | 0.7312 | 0.4454 |
| **AdaBoost** | 0.4132 | 0.7300 | 0.1476 |
| **Gradient Boosting** | 0.4195 | **0.7360** | 0.2104 |
| **XGBoost** | **0.4210** | 0.7351 | **0.4456** |

- **Key Takeaway:** `XGBoost` with `scale_pos_weight` achieves the highest `PR-AUC` (`0.4210`) and `F1` (`0.4456`), while `Gradient Boosting` edges ahead slightly on `ROC-AUC` (`0.7360`).

### Why Did X Happen?
- **Why did `AdaBoost` (`F1 = 0.1476`) and `GBM` (`F1 = 0.2104`) have low `F1` despite decent `ROC-AUC` (`~0.73–0.74`)?** Both were trained **without** class reweighting on imbalanced loan defaults (`~20%` charged off), so at threshold `0.5` they predict `Fully Paid` conservatively—driving high precision but very low recall. By contrast, `Random Forest` (`class_weight='balanced'`) and `XGBoost` (`scale_pos_weight`) hit `F1 ~0.445`.
- **Why is `PR-AUC ~0.42` realistic for credit default?** Origination-time credit risk is inherently noisy; borrowers with similar FICO/DTI still experience unpredictable income shocks. Scores `>> 0.8` on Lending Club usually indicate leaked post-origination columns like `total_pymnt`.

### Diagnostic Visualizations

| Plot / Visual | Why We Used It | How to Interpret It | Key Takeaway |
| :--- | :--- | :--- | :--- |
| **Boxplot** — Interest Rate vs. Status (`01_eda.png`) | Checks if defaulted loans (`Charged Off`) had higher interest rates upfront. | Compare the median line and middle 50% box between `Fully Paid` and `Charged Off`. | Charged-off loans clearly have higher median interest rates. |
| **Precision–Recall Curves** (`02_eval.png`) | Compares how accurately each ensemble catches defaults under class imbalance. | Higher curves (larger `AP`) mean better precision at the same recall level. | `XGBoost` (`AP = 0.421`) and `Gradient Boosting` (`0.420`) lead. |
| **Horizontal Bar Chart** — Top Features (`02_eval.png`) | Explains *which* borrower attributes drove `XGBoost`'s predictions. | Longer bars mean the model relied more heavily on that feature for splits. | `int_rate`, `term_months`, `grade`, and `dti` are the strongest risk signals. |

![EDA Diagnostics](./outputs/01_eda.png)
![Evaluation Diagnostics](./outputs/02_eval.png)

---

## 7. Hyperparameter Guide, Limitations & Production Notes

| Knob | What Raising It Does | Bias–Variance Effect |
| :--- | :--- | :--- |
| **`n_estimators` (`B`)** | Adds more trees | RF: cuts variance safely; Boosting: can overfit if too high |
| **`learning_rate` ($\eta$)** | Larger step per boosted tree | Faster convergence, higher overfitting risk |
| **`max_depth`** | Deeper feature interactions per tree | Lower bias, higher variance |
| **`subsample` / `colsample_bytree`** | Stronger row/feature randomness | Decorrelates trees, reduces overfitting |

- **Business Cost of Errors:** A **False Negative** (approving a borrower who defaults) loses loan principal; a **False Positive** (rejecting a good borrower) only forfeits interest margin—making recall/threshold tuning crucial.
- **Limitations & Next Steps:** Add **early stopping** on a validation set, compare **LightGBM/CatBoost** with native categorical handling, and run `RandomizedSearchCV` across depth, shrinkage, and regularization.

---

## 8. Interview / Viva Q&A

1. **How does Random Forest differ from plain Bagging?**
   In addition to bootstrap row sampling, Random Forest samples a random subset of features ($m \approx \sqrt{p}$) at *every split*, preventing one strong feature (`int_rate`) from dominating every tree and reducing tree correlation.
2. **Why did `XGBoost` crush `Gradient Boosting` on `F1` here?**
   `XGBoost` used `scale_pos_weight` to compensate for default imbalance, whereas `GradientBoostingClassifier` used unweighted probabilities at threshold `0.5`.
3. **Why is `AdaBoost` sensitive to noisy credit labels?**
   Its exponential loss assigns exponentially growing weights to misclassified rows, forcing later stumps to obsess over unfixable outliers.
4. **What is Out-of-Bag (OOB) evaluation?**
   Each bootstrap sample leaves out ~37% of training rows; evaluating each tree on its left-out rows gives an almost-free internal CV estimate.
5. **What is the difference between Hard and Soft Voting?**
   Hard voting takes the majority class label; soft voting averages class probabilities across base learners.

### General Topic Interview Questions

1. **What is the fundamental difference between Bagging and Boosting?**
   Bagging trains deep trees **in parallel** on bootstrap samples to reduce **variance**. Boosting trains shallow trees **sequentially**, each fixing prior errors, to reduce **bias**.
2. **Can a Random Forest extrapolate beyond its training target range?**
   No. Trees predict averages (or majority votes) of training leaf values, so they cannot output values higher than the max or lower than the min seen during training.
3. **How does XGBoost handle missing values automatically?**
   During split finding, it learns a **default direction** (left or right) for missing values at every node to maximize gain (*sparsity-aware split finding*).
4. **If your XGBoost model is overfitting, which hyperparameters do you tune first?**
   Lower `max_depth`, increase `min_child_weight` / `gamma` / `reg_alpha` / `reg_lambda`, lower `subsample` and `colsample_bytree`, reduce `learning_rate` with more trees, and use **early stopping**.
5. **When would you pick Random Forest over XGBoost?**
   When you want a fast, low-tuning baseline resilient to noisy labels that rarely overfits severely just by adding more trees.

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
    <tr>
      <td><strong>Ensemble Paradigms</strong></td>
      <td><strong>Voting (Hard / Soft)</strong></td>
      <td>Combines diverse models by majority class label or averaged probabilities.</td>
    </tr>
    <tr>
      <td><strong>Bagging Variants</strong></td>
      <td><strong>Pasting vs. Bagging</strong></td>
      <td>Sampling without replacement (pasting) vs. with replacement (enables OOB eval).</td>
    </tr>
    <tr>
      <td><strong>Bagging Variants</strong></td>
      <td><strong>Extra-Trees</strong></td>
      <td>Uses random split thresholds for faster training and lower variance.</td>
    </tr>
    <tr>
      <td><strong>Tree Encoding</strong></td>
      <td><strong>OOB Evaluation</strong></td>
      <td>Tests each bagged tree on the ~37% rows excluded from its bootstrap sample.</td>
    </tr>
  </tbody>
</table>

---

## 10. Setup & Execution

Open [walkthrough.ipynb](./walkthrough.ipynb) in Jupyter or Google Colab and run all cells top-to-bottom.
