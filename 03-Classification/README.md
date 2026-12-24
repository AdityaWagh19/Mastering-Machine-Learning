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

Different classification families make fundamentally different assumptions about how classes are separated in feature space:

### 2.1 Logistic Regression (Linear Discriminative)
Models the probability of the positive class by passing a linear combination of features through the sigmoid function:
$$P(y=1 \mid x) = \frac{1}{1 + e^{-(w^T x + b)}}$$
Trained by minimizing binary cross-entropy, it produces well-calibrated probabilities and directly interpretable weights, but can only learn linear decision boundaries unless features are engineered.

### 2.2 K-Nearest Neighbors (Non-Parametric, Instance-Based)
Makes no global assumption about data shape. To classify a new employee, KNN finds the $k$ closest training points (by Euclidean distance) and takes a distance-weighted vote. Because distances are dominated by whichever column has the largest numeric range (e.g., `MonthlyIncome` vs. `JobLevel`), **feature scaling is mandatory**. Performance also degrades as dimensionality grows (*curse of dimensionality*).

### 2.3 Gaussian Naive Bayes (Generative Probabilistic)
Uses Bayes' theorem to compute $P(y \mid x) \propto P(y)\prod_j P(x_j \mid y)$, assuming each feature follows a Gaussian distribution and that features are **conditionally independent** given the class. Even when independence is violated (e.g., `Age` and `TotalWorkingYears` are correlated), Naive Bayes often performs surprisingly well on small datasets and trains almost instantaneously.

### 2.4 Support Vector Machine with RBF Kernel (Maximum Margin)
Instead of merely separating classes, an SVM seeks the hyperplane with the **widest possible margin** between them. Using the **RBF (Radial Basis Function) kernel** $K(x, x') = \exp(-\gamma \|x - x'\|^2)$, it implicitly maps data into a higher-dimensional space to learn smooth, nonlinear boundaries. The hyperparameter $C$ controls the trade-off between a wide margin and fewer misclassifications.

### 2.5 Decision Tree (Axis-Aligned Partitioning)
Recursively splits data using threshold rules (e.g., `OverTime == Yes` and `MonthlyIncome < 3000`) chosen to maximize node purity via **Gini impurity** ($1 - \sum_k p_k^2$). Trees are scale-invariant and easy to explain, but deep unconstrained trees easily memorize training noise—requiring `max_depth` regularization.

---

## 3. Pipeline Architecture

```mermaid
flowchart LR
    A["HR Attrition CSV"] --> B["Drop Constant/ID Cols"]
    B --> C["Stratified 80/20 Split"]
    C --> D["StandardScaler + OneHotEncoder"]
    D --> E["LogReg | KNN | Gaussian NB | SVM (RBF) | Decision Tree"]
    E --> F["ROC Curves, PR-AUC, F1, Balanced Acc & Confusion Matrix"]
```

---

## 4. Setup & Execution

Open [walkthrough.ipynb](./walkthrough.ipynb) in Jupyter or Google Colab and run all cells top-to-bottom.
