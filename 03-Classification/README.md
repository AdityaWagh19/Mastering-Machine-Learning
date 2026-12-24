# 03-Classification: IBM HR Employee Attrition

End-to-end comparison of five classical supervised classifiers on **IBM HR Analytics Employee Attrition** (`1,470` employees, ~16.1% attrition rate).

---

## 1. Dataset Card

| Property | Detail |
| :--- | :--- |
| **Source** | Kaggle â€” [`pavansubhasht/ibm-hr-analytics-attrition-dataset`](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset) |
| **Dimensions** | 1,470 rows Ã— 35 columns |
| **Target** | `Attrition` (`Yes` = 1, `No` = 0; ~16.1% positive class) |

---

## 2. Theoretical Foundations

- **Logistic Regression (Linear Discriminative):** Models log-odds as a linear function $\ln\frac{P(y=1\mid x)}{P(y=0\mid x)} = w^T x + b$, trained via convex cross-entropy minimization. Well-calibrated probabilities and interpretable log-odds weights.
- **K-Nearest Neighbors (Non-Parametric Instance-Based):** Classifies $x$ by distance-weighted majority vote among its $k$ closest training points in $\mathbb{R}^d$. Makes no global parametric assumption, but degrades in high dimensions (curse of dimensionality) and requires feature scaling.
- **Gaussian Naive Bayes (Generative Probabilistic):** Applies Bayes' theorem under the conditional independence assumption:
  $$P(y \mid x) \propto P(y) \prod_{j=1}^d \mathcal{N}(x_j \mid \mu_{j,y}, \sigma^2_{j,y})$$
  Extremely fast with small sample sizes, though correlated HR features violate independence.
- **Support Vector Machine with RBF Kernel (Maximum-Margin):** Finds the separating hyperplane maximizing the margin in a reproducing kernel Hilbert space induced by $K(x, x') = \exp(-\gamma \|x - x'\|^2)$, balancing margin width against slack violations via $C$.
- **Decision Tree (CART):** Recursively partitions feature space with axis-aligned splits minimizing **Gini impurity** $G(t) = 1 - \sum_{k} p_k^2$. Interpretable and scale-invariant, but prone to high variance without `max_depth` constraints.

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
