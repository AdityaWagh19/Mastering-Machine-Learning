# 03-Classification: IBM HR Employee Attrition

End-to-end comparison of five classical supervised classifiers on **IBM HR Analytics Employee Attrition** (`1,470` employees, ~16.1% attrition rate).

---

## 1. Dataset Card

| Property | Detail |
| :--- | :--- |
| **Source** | Kaggle — [`pavansubhasht/ibm-hr-analytics-attrition-dataset`](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset) |
| **Dimensions** | 1,470 rows × 35 columns |
| **Target** | `Attrition` (`Yes` = 1, `No` = 0; ~16.1% positive class) |

---

## 2. Theoretical Foundations

### 2.0 Overview
**Classification** is a supervised learning task that assigns each observation $x \in \mathbb{R}^p$ to a discrete category $y \in \{0, 1, \dots, C-1\}$ by learning decision boundaries or class-conditional probabilities $P(y \mid x)$. When classes are imbalanced, raw accuracy can be misleading, so performance is evaluated using **Precision**, **Recall**, **F1-Score**, **ROC-AUC** (ranking across thresholds), and **PR-AUC** (precision–recall trade-off on the minority class).

### 2.1 Logistic Regression
- **How it works:** Passes a linear score $w^T x + b$ through the sigmoid function $\sigma(z) = \frac{1}{1 + e^{-z}}$ to output calibrated class probabilities, trained by minimizing binary cross-entropy.
- **Advantages:** Fast, convex (global optimum), well-calibrated probabilities, and interpretable log-odds weights; supports `class_weight='balanced'`.
- **Disadvantages:** Assumes a linear decision boundary in feature space; struggles with complex nonlinear interactions unless engineered.
- **When to use:** First baseline for any binary tabular classification task, especially when interpretability matters.

### 2.2 K-Nearest Neighbors (KNN)
- **How it works:** Stores the training set and classifies a query point by distance-weighted majority vote among its $k$ nearest neighbors in Euclidean space.
- **Advantages:** Non-parametric (can learn arbitrary curved boundaries), zero training time, intuitive.
- **Disadvantages:** Slow at prediction time ($O(n)$ distance checks), breaks down in high dimensions (*curse of dimensionality*), and completely fails without feature scaling.
- **When to use:** Small-to-medium, low-dimensional, well-scaled datasets with local cluster structure.

### 2.3 Gaussian Naive Bayes
- **How it works:** Applies Bayes' theorem $P(y \mid x) \propto P(y)\prod_j \mathcal{N}(x_j \mid \mu_{j,y}, \sigma^2_{j,y})$, modeling each feature as an independent Gaussian per class.
- **Advantages:** Extremely fast training and inference, works well with very little data, naturally handles multi-class problems.
- **Disadvantages:** Conditional independence assumption is routinely violated by correlated HR features (e.g., `Age`, `MonthlyIncome`), leading to overconfident probability estimates.
- **When to use:** Ultra-fast baseline, small datasets, or high-dimensional sparse data (Multinomial/Bernoulli NB).

### 2.4 Support Vector Machine (SVM — RBF Kernel)
- **How it works:** Finds the maximum-margin separating hyperplane in a kernel-induced space via $K(x, x') = \exp(-\gamma \|x - x'\|^2)$, trading margin width against misclassifications via $C$.
- **Advantages:** Effective in high dimensions, captures smooth nonlinear boundaries, and resistant to overfitting when $C$ is tuned.
- **Disadvantages:** Training scales poorly ($O(n^2)$–$O(n^3)$) on large datasets; requires feature scaling and `probability=True` (Platt scaling) for calibrated probabilities.
- **When to use:** Small-to-medium datasets (< 20k rows) with complex, smooth class boundaries.

### 2.5 Decision Tree (CART)
- **How it works:** Recursively splits data using axis-aligned thresholds that minimize node **Gini impurity** ($1 - \sum_k p_k^2$).
- **Advantages:** No feature scaling needed, handles mixed types naturally, and produces human-readable `if-else` rules.
- **Disadvantages:** High variance (small data changes alter the tree), axis-aligned staircase boundaries, and severe overfitting without `max_depth`/`min_samples_leaf` limits.
- **When to use:** Rule extraction, interpretability, or as the building block for ensembles (Random Forest / XGBoost).

---

## 3. Pipeline Architecture

```mermaid
flowchart LR
    A["HR Dataset"] --> B["Stratified Split"]
    B --> C["Standardization & Encoding"]
    C --> D["Parametric & Kernel Classifiers"]
    D --> E["ROC, PR-AUC & Confusion Matrix"]
```

---

## 4. Inputs & Outputs

| Submodel / Classifier | Input Type | Features / Data Used | Output Type | What Is Produced |
| :--- | :--- | :--- | :--- | :--- |
| **Logistic Regression** | Standardized numeric + One-Hot categoricals | Age, income, overtime, tenure, satisfaction, department, role | Binary label (`0/1`) + probability | Interpretable linear attrition probability (`class_weight='balanced'`) |
| **K-Nearest Neighbors (`k=7`)** | Standardized numeric + One-Hot categoricals | Distance-weighted 7 nearest employees in Euclidean space | Binary label (`0/1`) + vote probability | Local neighborhood attrition classification |
| **Gaussian Naive Bayes** | Standardized numeric + One-Hot categoricals | Per-class Gaussian mean/variance assuming feature independence | Binary label (`0/1`) + posterior | Ultra-fast probabilistic attrition baseline |
| **SVM (RBF Kernel)** | Standardized numeric + One-Hot categoricals | Nonlinear radial kernel similarity between employee profiles | Binary label (`0/1`) + Platt probability | Maximum-margin nonlinear attrition boundary |
| **Decision Tree (`max_depth=5`)** | Standardized numeric + One-Hot categoricals | Axis-aligned threshold rules minimizing Gini impurity | Binary label (`0/1`) + leaf ratio | Human-readable `if-else` attrition rules |

**Key Design Choices:**
- **StandardScaler vs. Unscaled Features:** Mandatory for KNN (Euclidean distance) and SVM (RBF kernel $\|x - x'\|^2$) so `MonthlyIncome` (thousands) does not drown out `JobLevel` (1–5). Trees are scale-invariant but share the unified `ColumnTransformer`.
- **ROC-AUC & PR-AUC vs. Accuracy:** With ~16.1% attrition, predicting "No" for everyone gives ~83.9% accuracy; PR-AUC and Balanced Accuracy expose minority-class performance.

---

## 5. Setup & Execution

Open [walkthrough.ipynb](./walkthrough.ipynb) in Jupyter or Google Colab and run all cells top-to-bottom.
---

## 6. Key Terms & Concepts

| Concept | What It Is & Why It's Used | Common Types / Choice Used Here |
| :--- | :--- | :--- |
| **Kernels (Kernel Trick)** | Implicitly maps non-separable data into a higher-dimensional space where a linear boundary works, without computing coordinates directly. | **Linear**, **Polynomial**, **Sigmoid**, **RBF / Gaussian** (measures local radial similarity via $\gamma$—*used in SVM*). |
| **Link & Activation Functions** | Maps unbounded linear scores $w^T x + b$ into valid class probabilities in $[0, 1]$. | **Logit** (log-odds), **Sigmoid** (binary probability—*used in Logistic Regression*), **Softmax** (multi-class). |
| **Impurity Criteria** | Measures how mixed the classes are inside a tree node to choose the best split threshold. | **Gini Impurity** ($1 - \sum p_k^2$—*used in CART Decision Tree*), **Entropy / Information Gain** ($-\sum p_k \log p_k$). |
| **Probability Calibration** | Adjusts raw model scores so predicted probabilities match true empirical frequencies. | **Platt Scaling** (logistic fit—*used in `SVC(probability=True)`*), **Isotonic Regression** (non-parametric). |
| **Classification Diagnostics** | Visualizes trade-offs between false positives and false negatives across decision thresholds. | **Confusion Matrix** (TP/FP/TN/FN counts), **ROC Curve** (TPR vs. FPR), **PR Curve** (Precision vs. Recall). |
| **Curse of Dimensionality** | As feature count $d$ grows, data becomes sparse and pairwise distances lose contrast, hurting distance-based models like KNN. | Mitigated by **feature scaling**, **regularization**, or **dimensionality reduction**. |
