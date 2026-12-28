# 03-Classification: IBM HR Employee Attrition

Predicts employee attrition across `1,470` IBM HR records (`~16.1%` positive class). Compares **Logistic Regression**, **KNN**, **Gaussian Naive Bayes**, **SVM (RBF)**, and **Decision Tree (CART)** on a unified scaled pipeline. **Headline result:** `SVM (RBF)` leads ranking (`PR-AUC = 0.5678`, `ROC-AUC = 0.8160`), while `Logistic Regression` leads thresholded balance (`F1 = 0.4511`, `Balanced Acc = 0.7058`).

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

### 2.6 Multiclass, Multilabel & SVM Primal/Dual Notes
- **Multiclass & Multilabel Extensions:** Although attrition is binary, linear/SVM models extend to $C > 2$ classes via **Softmax Regression**, **One-vs-Rest (OvR)**, or **One-vs-One (OvO)**. **Multilabel** tasks allow multiple binary tags per row; **Multioutput** generalizes each label to multiclass values.
- **SVM Primal vs. Dual Problem:** The primal optimizes weights $w$ directly ($O(p)$ variables). Rewriting it in the **dual** form expresses the solution strictly in terms of dot products $x_i^T x_j$—enabling the **kernel trick** to replace dot products with $K(x_i, x_j)$ without computing high-dimensional coordinates.
- **Decision Tree (CART) Complexity:** Training takes roughly $O(n m \log n)$ (for $m$ features), while prediction is ultra-fast at $O(\log n)$ depth comparisons.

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

## 5. Complexity & Model Assumptions

| Classifier | Train Time | Inference Time | Space | Key Assumption | Optimum Guarantee |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **Logistic Regression** | $O(n p t)$ | $O(p)$ | $O(p)$ | Linear log-odds boundary | **Global** (convex) |
| **KNN (`k=7`)** | $O(1)$ (lazy) | $O(n p)$ | $O(n p)$ | Local smoothness; meaningful $L_2$ metric | Non-parametric |
| **Gaussian NB** | $O(n p)$ | $O(p C)$ | $O(p C)$ | Conditional feature independence; Gaussian | **Global** (MLE) |
| **SVM (RBF)** | $O(n^2)$–$O(n^3)$ | $O(n_{\text{sv}} p)$ | $O(n_{\text{sv}} p)$ | Smooth radial similarity in scaled space | **Global** (convex QP) |
| **Decision Tree** | $O(n p \log n)$ | $O(\text{depth})$ | $O(\text{nodes})$ | Axis-aligned separable regions | **Greedy** (local splits) |

---

## 6. Experimental Results & Diagnostic Visualizations

Executed end-to-end on `WA_Fn-UseC_-HR-Employee-Attrition.csv` (`1,470 × 35`, `03-Classification/walkthrough.ipynb`):

| Classifier | PR-AUC | ROC-AUC | F1 | Balanced Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 0.5612 | 0.8032 | **0.4511** | **0.7058** |
| **KNN (k=7)** | 0.2959 | 0.6212 | 0.1754 | 0.5431 |
| **Gaussian NB** | 0.3193 | 0.7032 | 0.3735 | 0.6516 |
| **SVM (RBF)** | **0.5678** | **0.8160** | 0.4348 | 0.6454 |
| **Decision Tree** | 0.3282 | 0.6527 | 0.4425 | 0.6830 |

- **Key Takeaway:** `SVM (RBF)` leads on ranking metrics (`PR-AUC = 0.5678`, `ROC-AUC = 0.8160`), while `Logistic Regression` achieves the strongest thresholded balance (`F1 = 0.4511`, `Balanced Acc = 0.7058`).

### Why Did X Happen?
- **Why did `KNN (k=7)` perform far worse (`PR-AUC = 0.2959`) than `SVM (RBF)` (`0.5678`)?** One-Hot Encoding expands the 30 HR columns into ~50+ dimensions where sparse binary indicators dilute Euclidean distances (**curse of dimensionality**). `SVM (RBF)` learns weighted support vectors instead of trusting equal-weight distances.
- **Why did `Gaussian NB` trail linear/kernel models (`PR-AUC = 0.3193`)?** HR features like `Age`, `TotalWorkingYears`, `YearsAtCompany`, and `MonthlyIncome` are strongly correlated—directly violating Naive Bayes' conditional independence assumption.
- **Why did `SVM (RBF)` win `PR-AUC` (`0.5678`) while `Logistic Regression` won `F1` (`0.4511`)?** At default threshold `0.5`, Platt-scaled SVM probabilities remain slightly conservative (`Balanced Acc = 0.6454`), whereas `class_weight='balanced'` Logistic Regression pushes recall higher (`0.7058`).

### Diagnostic Visualizations

| Plot / Visual | Why We Used It | How to Interpret It | Key Takeaway |
| :--- | :--- | :--- | :--- |
| **Grouped Bar Chart** — OverTime vs. Attrition (`01_eda.png`) | Checks whether working overtime increases attrition risk. | Compare the height of the `Yes` (attrition) bar between `OverTime=Yes` and `No`. | Employees working overtime leave at a noticeably higher rate. |
| **Boxplot** — Monthly Income (`01_eda.png`) | Compares salary distributions between employees who stayed vs. left. | Lower median line and lower box = lower typical pay for that group; dots = high-salary outliers. | Employees who left had a lower median monthly income. |
| **ROC Curves** (`02_eval.png`) | Measures how well each classifier separates leavers from stayers across all thresholds. | Curves closer to the top-left corner are better; the dashed diagonal (`AUC = 0.5`) is random guessing. | `SVM (RBF)` (`0.816`) and `Logistic Regression` (`0.803`) separate classes best. |
| **Confusion Matrix** (`02_eval.png`) | Shows exact correct and incorrect counts for the best model (`SVM (RBF)`). | Top-left & bottom-right = correct; top-right = false alarms; bottom-left = missed leavers. | Highlights how many actual attrition cases were caught vs. missed at `0.5`. |

![EDA Diagnostics](./outputs/01_eda.png)
![Evaluation Diagnostics](./outputs/02_eval.png)

---

## 7. Hyperparameter Guide, Limitations & Production Notes

| Knob | What Raising It Does | Bias–Variance Effect |
| :--- | :--- | :--- |
| **`C` (SVM / LogReg)** | Penalizes training errors more strictly | Lower bias, higher variance |
| **`gamma` (SVM RBF)** | Shrinks each support vector's influence radius | Tighter local islands (higher variance) |
| **`n_neighbors` (`k` in KNN)** | Averages over more neighbors | Higher bias, smoother boundary |
| **`max_depth` (Decision Tree)** | Allows deeper nested rules | Lower bias, higher variance |

- **Business Cost of Errors:** A **False Negative** (missed departure) incurs recruiting/onboarding costs; a **False Positive** triggers unnecessary retention checks.
- **Limitations & Next Steps:** Only `1,470` rows (small test set ~294 rows), so single-split variance is high. Next steps: nested `StratifiedKFold` CV, `GridSearchCV` over `(C, gamma)`, and precision–recall threshold optimization.

---

## 8. Interview / Viva Q&A

1. **Why is `StandardScaler` mandatory for KNN and SVM but not Decision Trees?**
   KNN and RBF-SVM compute Euclidean distances where large-range features (`MonthlyIncome`) dominate small-range ones (`JobLevel`). Trees only compare single-feature thresholds.
2. **What is the SVM dual problem, and why does it matter?**
   The dual formulation depends only on inner products $x_i^T x_j$, enabling the **kernel trick** to fit nonlinear boundaries without explicitly transforming data into infinite dimensions.
3. **Why did `KNN` underperform after One-Hot Encoding?**
   Added sparse binary dimensions cause pairwise distances to concentrate (**curse of dimensionality**), making nearest neighbors less informative.
4. **How does `Decision Tree` impurity differ between Gini and Entropy?**
   Both yield very similar splits in practice; Gini ($1 - \sum p_k^2$) avoids logarithms (slightly faster), while Entropy slightly favors more balanced splits.
5. **What is the difference between Multilabel and Multioutput classification?**
   Multilabel predicts multiple binary tags per instance; Multioutput allows each output label to have multiple possible values.

### General Topic Interview Questions

1. **Why does Logistic Regression use Binary Cross-Entropy (Log Loss) instead of MSE?**
   Combining MSE with a sigmoid activation creates a non-convex loss surface with local minima. Log Loss is strictly convex, guaranteeing a single global optimum.
2. **Explain the difference between Generative and Discriminative classifiers with examples.**
   Discriminative models learn $P(y \mid x)$ or decision boundaries directly (Logistic Regression, SVM). Generative models learn the joint distribution $P(x, y) = P(x \mid y)P(y)$ (Naive Bayes, LDA).
3. **What is the zero-probability problem in Naive Bayes, and how do you fix it?**
   If a feature value never appeared with a class during training, its likelihood is `0`, wiping out the entire product. Fix it with **Laplace (add-1) smoothing**.
4. **Why is KNN called a lazy learner, and what happens when `K` is too small vs. too large?**
   It stores data and does no training (`O(1)`), shifting all cost to prediction time. Small `K` (e.g., `K=1`) overfits (high variance); large `K` oversmooths (high bias).
5. **What is Hinge Loss and how does it compare to Log Loss?**
   SVMs minimize Hinge Loss ($\max(0, 1 - y f(x))$), which gives **exact zero penalty** once a point is beyond the margin. Log Loss keeps gently penalizing correctly classified points to improve probability calibration.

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
      <td rowspan="3"><strong>Kernels (Kernel Trick)</strong></td>
      <td><strong>Linear Kernel</strong></td>
      <td>Standard dot product x · x′; equivalent to a linear hyperplane.</td>
    </tr>
    <tr>
      <td><strong>Polynomial Kernel</strong></td>
      <td>Computes (x · x′ + c)ᵈ; models curved feature interactions of degree d.</td>
    </tr>
    <tr>
      <td><strong>Sigmoid Kernel</strong></td>
      <td>Uses tanh(α x · x′ + c); behaves similarly to a two-layer neural activation.</td>
    </tr>
    <tr>
      <td rowspan="3"><strong>Probability Mappings</strong></td>
      <td><strong>Logit</strong></td>
      <td>Log-odds ln(p / (1 − p)); linearizes binary probability modeling.</td>
    </tr>
    <tr>
      <td><strong>Sigmoid</strong> <em>(used)</em></td>
      <td>Squashes linear scores into (0, 1) for binary classification.</td>
    </tr>
    <tr>
      <td><strong>Softmax</strong></td>
      <td>Generalizes sigmoid to C &gt; 2 mutually exclusive classes.</td>
    </tr>
    <tr>
      <td rowspan="2"><strong>Impurity Criteria</strong></td>
      <td><strong>Gini Impurity</strong> <em>(used in Tree)</em></td>
      <td>Measures node class mix (1 − ∑ pₖ²); fast default for CART splits.</td>
    </tr>
    <tr>
      <td><strong>Entropy / Info Gain</strong></td>
      <td>Information-theoretic impurity (−∑ pₖ log pₖ); slightly slower due to logs.</td>
    </tr>
    <tr>
      <td rowspan="2"><strong>Probability Calibration</strong></td>
      <td><strong>Platt Scaling</strong> <em>(used in SVM)</em></td>
      <td>Fits a logistic curve over raw decision scores (<code>probability=True</code>).</td>
    </tr>
    <tr>
      <td><strong>Isotonic Regression</strong></td>
      <td>Non-parametric monotonic calibration; needs more data than Platt scaling.</td>
    </tr>
    <tr>
      <td rowspan="2"><strong>Evaluation Diagnostics</strong></td>
      <td><strong>Confusion Matrix</strong></td>
      <td>Table of TP, FP, TN, and FN counts at a chosen threshold.</td>
    </tr>
    <tr>
      <td><strong>ROC Curve</strong></td>
      <td>Plots True Positive Rate vs. False Positive Rate across all thresholds.</td>
    </tr>
    <tr>
      <td><strong>Dimensionality Effect</strong></td>
      <td><strong>Curse of Dimensionality</strong></td>
      <td>High feature counts make Euclidean distances concentrate, degrading KNN without scaling.</td>
    </tr>
    <tr>
      <td><strong>Multiclass Extensions</strong></td>
      <td><strong>OvR / OvO</strong></td>
      <td>One-vs-Rest trains C binary models; One-vs-One trains C(C−1)/2 pairwise models.</td>
    </tr>
    <tr>
      <td><strong>Multiclass Extensions</strong></td>
      <td><strong>Multilabel vs. Multioutput</strong></td>
      <td>Multiple binary tags per row vs. multiple multiclass targets per row.</td>
    </tr>
    <tr>
      <td><strong>SVM Optimization</strong></td>
      <td><strong>Primal vs. Dual Form</strong></td>
      <td>Dual expresses SVM via inner products, enabling the kernel trick.</td>
    </tr>
  </tbody>
</table>

---

## 10. Setup & Execution

Open [walkthrough.ipynb](./walkthrough.ipynb) in Jupyter or Google Colab and run all cells top-to-bottom.
