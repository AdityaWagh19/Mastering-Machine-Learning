# 06-Dimensionality-Reduction: Smartphone Motion Embeddings

End-to-end linear, supervised, and manifold dimensionality reduction on **Human Activity Recognition with Smartphones (UCI HAR)** (`10,299` samples Ã— `561` features across 6 activities).

---

## 1. Dataset Card

| Property | Detail |
| :--- | :--- |
| **Source** | Kaggle â€” [`uciml/human-activity-recognition-with-smartphones`](https://www.kaggle.com/datasets/uciml/human-activity-recognition-with-smartphones) |
| **Dimensions** | `train.csv` (7,352 Ã— 563), `test.csv` (2,947 Ã— 563) |
| **Classes (6)** | `WALKING`, `WALKING_UPSTAIRS`, `WALKING_DOWNSTAIRS`, `SITTING`, `STANDING`, `LAYING` |

---

## 2. Theoretical Foundations

High-dimensional spaces suffer from the **curse of dimensionality** (pairwise distances concentrate, sample complexity grows exponentially). We compare three paradigms:
- **PCA (Unsupervised Linear):** Finds orthogonal directions maximizing total variance by eigendecomposing the covariance matrix $\Sigma = \frac{1}{n}X^T X$. Optimal linear reconstruction in $L_2$ sense, but ignores class labels.
- **LDA (Supervised Linear):** Projects onto at most $C - 1$ axes maximizing the Fisher criterion (ratio of between-class scatter $S_B$ to within-class scatter $S_W$):
  $$J(W) = \frac{\det(W^T S_B W)}{\det(W^T S_W W)}$$
- **t-SNE (Nonlinear Manifold):** Converts high-dimensional Euclidean distances into conditional Gaussian probabilities $p_{j|i}$ and minimizes $\text{KL}(P \| Q)$ against low-dimensional Student-$t$ ($df=1$) probabilities $q_{ij}$. The heavy-tailed $t$-distribution alleviates the "crowding problem" and reveals local cluster structure, though global distances are not preserved.

---

## 3. Pipeline Architecture

```mermaid
flowchart LR
    A["561-D Sensor Signals"] --> B["StandardScaler (Fit on Train)"]
    B --> C1["PCA (95% Var & 2D)"]
    B --> C2["LDA (5-D & 2D)"]
    B --> C3["PCA(50) -> t-SNE (2D)"]
    C1 --> D["Downstream Logistic Regression Accuracy + 2D Silhouette"]
    C2 --> D
    C3 --> D
```

---

## 4. Setup & Execution

Open [walkthrough.ipynb](./walkthrough.ipynb) in Jupyter or Google Colab and run all cells top-to-bottom.
