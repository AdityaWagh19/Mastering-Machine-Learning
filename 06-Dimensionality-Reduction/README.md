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

### 2.0 Overview
**Dimensionality reduction** maps high-dimensional data $X \in \mathbb{R}^{n \times p}$ into a compact representation $Z \in \mathbb{R}^{n \times k}$ ($k \ll p$) while preserving essential structure. Reducing dimensions mitigates the **curse of dimensionality**, removes redundant collinearity, speeds up downstream training, and enables 2D/3D visual inspection via unsupervised linear projections, supervised discriminant projections, or nonlinear manifold embeddings.

High-dimensional datasets suffer from the **curse of dimensionality**: correlated features inflate model variance and distance metrics lose contrast.

### 2.1 Principal Component Analysis (PCA)
- **How it works:** Projects standardized data onto orthogonal eigenvectors of the covariance matrix $\Sigma = \frac{1}{n}X^T X$, ordered by explained variance. Choosing `n_components=0.95` retains 95% of variance while discarding redundant noise.
- **Advantages:** Fast, deterministic, removes multicollinearity, and supports out-of-sample `.transform(X_test)` for downstream models.
- **Disadvantages:** Unsupervised (high-variance directions may not separate classes); linear only; principal components are linear combinations that are harder to interpret than raw features.
- **When to use:** Pre-reducing wide correlated features before linear models, clustering, or t-SNE.

### 2.2 Linear Discriminant Analysis (LDA)
- **How it works:** Supervised projection finding at most $C - 1$ axes (5 for 6 classes) that maximize between-class scatter $S_B$ relative to within-class scatter $S_W$:
  $$J(W) = \frac{\det(W^T S_B W)}{\det(W^T S_W W)}$$
- **Advantages:** Directly optimizes class separability; compresses 561 dimensions down to 5 while preserving near-full classification accuracy.
- **Disadvantages:** Requires labeled training data; capped at $C - 1$ dimensions; assumes roughly Gaussian classes with shared covariance.
- **When to use:** Supervised compression when class separation is the primary goal.

### 2.3 t-SNE (t-Distributed Stochastic Neighbor Embedding)
- **How it works:** Converts high-dimensional pairwise distances into Gaussian probabilities $p_{j|i}$ and arranges points in 2D using a heavy-tailed Student-$t$ distribution $q_{ij}$ by minimizing $\text{KL}(P \| Q)$.
- **Advantages:** Unmatched at revealing local nonlinear clusters and sub-manifolds in 2D/3D plots.
- **Disadvantages:** Computationally expensive ($O(n^2)$ or $O(n \log n)$), non-deterministic, has no `.transform()` for new points, and global inter-cluster distances/sizes are not reliable.
- **When to use:** Exploratory visualization only—never as an input feature transformer for production models.

---

## 3. Pipeline Architecture

```mermaid
flowchart LR
    A["561-D Sensor Matrix"] --> B["Standardization"]
    B --> C["Linear & Manifold Projections"]
    C --> D["Downstream Accuracy & Silhouette"]
```

---

## 4. Inputs & Outputs

| Submodel / Projection | Input Type | Features / Data Used | Output Type | What Is Produced |
| :--- | :--- | :--- | :--- | :--- |
| **Full Baseline (561-D)** | Standardized 561-D sensor matrix | All accelerometer & gyroscope time/frequency features | Downstream class label (`0..5`) | Reference Logistic Regression accuracy on uncompressed data |
| **PCA (95% Var & 2D)** | Standardized 561-D sensor matrix (unsupervised) | Orthogonal directions maximizing total variance | Compressed matrix (~100-D) + 2D coords | Noise-filtered features, downstream accuracy & 2D scatter |
| **LDA (5-D & 2D)** | Standardized 561-D matrix + `Activity` labels (supervised) | Fisher discriminant axes maximizing class separation | 5-D discriminant features + 2D coords | Compact supervised embedding preserving near-full accuracy |
| **t-SNE (2D Manifold)** | 50-D PCA pre-reduced sensor features | Pairwise neighborhood probabilities via Student-$t$ kernel | 2D visualization coordinates | Sharp nonlinear 2D activity cluster map + silhouette score |

**Key Design Choices:**
- **PCA(50) Before t-SNE vs. Raw 561-D t-SNE:** Pre-reducing to 50 PCs removes high-dimensional sensor noise and speeds up pairwise distance computation without losing local manifold structure.
- **Subject-Disjoint Split (`train.csv` / `test.csv`):** Prevents the same person's motion signature from appearing in both train and test.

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
      <td rowspan="2"><strong>Linear Algebra Tools</strong></td>
      <td><strong>Covariance Matrix</strong></td>
      <td>Captures pairwise linear variance across all 561 standardized sensors.</td>
    </tr>
    <tr>
      <td><strong>Eigendecomposition / SVD</strong> <em>(PCA)</em></td>
      <td>Extracts orthogonal axes ordered by explained variance ratio.</td>
    </tr>
    <tr>
      <td rowspan="3"><strong>Supervised Projections</strong></td>
      <td><strong>Within-Class Scatter (S_W)</strong></td>
      <td>Measures spread of samples around their own activity class mean.</td>
    </tr>
    <tr>
      <td><strong>Between-Class Scatter (S_B)</strong></td>
      <td>Measures spread of class means around the global mean.</td>
    </tr>
    <tr>
      <td><strong>Fisher Criterion</strong> <em>(LDA)</em></td>
      <td>Maximizes det(Wᵀ S_B W) / det(Wᵀ S_W W) for maximum class separation.</td>
    </tr>
    <tr>
      <td rowspan="2"><strong>Manifold Embedding</strong></td>
      <td><strong>Student-<em>t</em> Kernel</strong> <em>(t-SNE 2D)</em></td>
      <td>Heavy-tailed 2D distribution preventing the <strong>Crowding Problem</strong>.</td>
    </tr>
    <tr>
      <td><strong>KL Divergence</strong></td>
      <td>Asymmetric loss minimized by t-SNE to align 2D and high-D neighborhoods.</td>
    </tr>
    <tr>
      <td><strong>Splitting Protocol</strong></td>
      <td><strong>Subject-Disjoint Split</strong> <em>(used)</em></td>
      <td>Keeps each participant strictly in <code>train.csv</code> or <code>test.csv</code> to avoid identity leakage.</td>
    </tr>
  </tbody>
</table>

---

## 7. Experimental Results

Executed end-to-end on UCI HAR (`train.csv` `7,352 × 563`, `test.csv` `2,947 × 563`, `06-Dimensionality-Reduction/walkthrough.ipynb`):

| Representation | Dimensions | Downstream Test Accuracy | 2D Silhouette Score |
| :--- | :---: | :---: | :---: |
| **Full (561-D)** | 561 | 0.9545 | — |
| **PCA (95% Variance / 2D)** | 102 | 0.9304 | 0.0139 |
| **LDA (Supervised 5-D / 2D)** | **5** | **0.9650** | **0.2439** |
| **t-SNE (2D Manifold)** | 2 | — | 0.2085 |

- **Key Takeaway:** Supervised `LDA` compresses 561 sensor features down to just **5 dimensions** while improving downstream Logistic Regression accuracy from `0.9545` to `0.9650`, and `t-SNE` reveals crisp 2D activity clusters (`Silhouette = 0.2085` vs. `0.0139` for 2D PCA).

### Diagnostic Visualizations

| Plot / Visual | Why We Used It | How to Interpret It | Key Takeaway |
| :--- | :--- | :--- | :--- |
| **Horizontal Bar Chart** — Activity Counts (`01_eda.png`) | Verifies that all 6 physical activities have similar sample counts. | Roughly equal bar lengths mean no severe class imbalance. | All 6 activities are well-balanced (~1,000–1,400 rows each in train). |
| **2D Embedding Scatter Plots** (`02_eval.png`) | Compares how well `PCA`, `LDA`, and `t-SNE` separate the 6 activities in 2D. | Each color is an activity; less color overlap and higher `Sil` (Silhouette) = cleaner separation. | `PCA` overlaps heavily (`Sil = 0.014`), whereas `LDA` (`0.244`) and `t-SNE` (`0.209`) form clear islands. |

![EDA Diagnostics](./outputs/01_eda.png)
![Evaluation Diagnostics](./outputs/02_eval.png)
