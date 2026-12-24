# 06-Dimensionality-Reduction: Smartphone Motion Embeddings

End-to-end linear, supervised, and manifold dimensionality reduction on **Human Activity Recognition with Smartphones (UCI HAR)** (`10,299` samples × `561` features across 6 activities).

---

## 1. Dataset Card

| Property | Detail |
| :--- | :--- |
| **Source** | Kaggle — [`uciml/human-activity-recognition-with-smartphones`](https://www.kaggle.com/datasets/uciml/human-activity-recognition-with-smartphones) |
| **Dimensions** | `train.csv` (7,352 × 563), `test.csv` (2,947 × 563) |
| **Classes (6)** | `WALKING`, `WALKING_UPSTAIRS`, `WALKING_DOWNSTAIRS`, `SITTING`, `STANDING`, `LAYING` |

---

## 2. Theoretical Foundations

When datasets have hundreds of correlated sensor features, models face the **curse of dimensionality**: distances between points become less informative, training slows down, and models overfit. Dimensionality reduction compresses $p$ features into $k \ll p$ informative coordinates.

### 2.1 Principal Component Analysis (PCA — Unsupervised Linear)
PCA finds orthogonal directions (principal components) along which the data varies the most, by eigendecomposing the covariance matrix $\Sigma = \frac{1}{n}X^T X$. Keeping enough components to explain 95% of total variance removes redundant noise while retaining most signal. Because PCA is **unsupervised**, it preserves high-variance directions even if they don't separate classes.

### 2.2 Linear Discriminant Analysis (LDA — Supervised Linear)
Unlike PCA, **LDA uses class labels** to find axes that simultaneously pull different classes far apart ($S_B$, between-class scatter) and keep each class tight ($S_W$, within-class scatter):
$$J(W) = \frac{\det(W^T S_B W)}{\det(W^T S_W W)}$$
With $C = 6$ activity classes, LDA produces at most $C - 1 = 5$ discriminant axes—often matching full 561-D classification accuracy in just 5 dimensions.

### 2.3 t-SNE (Nonlinear Manifold Visualization)
Linear projections cannot untangle curved manifolds. **t-SNE** converts high-dimensional distances into conditional probabilities $p_{j|i}$ and arranges points in 2D so that low-dimensional Student-$t$ probabilities $q_{ij}$ match them by minimizing $\text{KL}(P \| Q)$. Using a heavy-tailed $t$-distribution prevents distant points from crowding together. **Important caveat:** t-SNE is meant for *visualization*, not downstream feature pipelines, and cluster sizes/distances in a t-SNE plot should not be over-interpreted.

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
