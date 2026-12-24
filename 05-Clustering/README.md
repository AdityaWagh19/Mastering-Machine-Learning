# 05-Clustering: Spotify Audio DNA Segmentation

End-to-end unsupervised clustering comparison on the **Spotify Tracks Dataset** (`114,000` tracks across 125 genres).

---

## 1. Dataset Card

| Property | Detail |
| :--- | :--- |
| **Source** | Kaggle — [`maharshipandya/spotify-tracks-dataset`](https://www.kaggle.com/datasets/maharshipandya/spotify-tracks-dataset) |
| **Features** | 9 continuous audio descriptors (`danceability`, `energy`, `loudness`, `speechiness`, `acousticness`, `instrumentalness`, `liveness`, `valence`, `tempo`) |

---

## 2. Theoretical Foundations

### 2.0 Overview
**Clustering** is an unsupervised learning paradigm that groups observations into coherent clusters without using ground-truth labels, maximizing intra-cluster similarity while minimizing inter-cluster similarity. Because similarity depends on geometry or density, feature standardization is critical. Clustering methods span **centroid-based** partitioning, **hierarchical** dendrograms, **density-based** discovery, and **probabilistic mixture** models.

Because clustering is unsupervised, **feature standardization** ($\mu=0, \sigma=1$) is required before distance computation so wide-range features (`tempo`) do not dominate bounded ones (`danceability`).

### 2.1 K-Means
- **How it works:** Minimizes within-cluster sum of squares $J = \sum_{k=1}^K \sum_{x_i \in C_k} \|x_i - \mu_k\|_2^2$ by alternating between assigning points to the nearest centroid and updating centroids.
- **Advantages:** Fast ($O(nKt)$), scalable to large datasets, simple to interpret via cluster centroids.
- **Disadvantages:** Requires choosing $K$ upfront; assumes spherical, equal-variance clusters; sensitive to outliers and initialization (mitigated by `k-means++`).
- **When to use:** Large datasets with roughly compact, convex segments.

### 2.2 Hierarchical Clustering (Ward Linkage)
- **How it works:** Starts with each point as a singleton cluster and greedily merges the pair $(A, B)$ that causes the smallest increase in total within-cluster variance.
- **Advantages:** Produces a full dendrogram (no need to commit to $K$ before inspecting structure); deterministic.
- **Disadvantages:** $O(n^2)$ memory and $O(n^2 \log n)$ time make it impractical above ~20k rows; greedy merges cannot be undone.
- **When to use:** Small-to-medium datasets where exploring a hierarchy of sub-clusters is valuable.

### 2.3 DBSCAN (Density-Based Spatial Clustering)
- **How it works:** Connects points within radius $\varepsilon$ that have at least `min_samples` neighbors (core points) into dense regions, leaving sparse points unlabeled (`-1`).
- **Advantages:** Discovers arbitrary non-convex shapes, automatically detects outliers/noise, and does not require specifying $K$.
- **Disadvantages:** Sensitive to `eps` and `min_samples`; struggles when clusters have widely varying densities or high dimensionality.
- **When to use:** Spatial or noisy datasets with non-spherical clusters and expected outliers.

### 2.4 Gaussian Mixture Models (GMM)
- **How it works:** Models data as a mixture of $K$ multivariate Gaussians $p(x) = \sum_{k=1}^K \pi_k \mathcal{N}(x \mid \mu_k, \Sigma_k)$ fitted via Expectation-Maximization (EM).
- **Advantages:** Soft probabilistic assignments (tracks can belong 70% to chill, 30% to acoustic) and flexible elliptical covariance shapes.
- **Disadvantages:** Slower than K-Means, can converge to local optima, and estimates many covariance parameters in high dimensions.
- **When to use:** Overlapping, elongated clusters where uncertainty/soft membership is useful.

### 2.5 Internal Evaluation Metrics
- **Silhouette Score ($\in [-1, 1]$, higher better):** Cohesion vs. separation.
- **Davies–Bouldin Index (lower better):** Average cluster overlap ratio.
- **Calinski–Harabasz Index (higher better):** Between-cluster vs. within-cluster variance ratio.

---

## 3. Pipeline Architecture

```mermaid
flowchart LR
    A["Audio Descriptors"] --> B["Standardization"]
    B --> C["Centroid, Density & Mixture Models"]
    C --> D["Internal Validity Indices"]
    D --> E["2D PCA Projection"]
```

---

## 4. Inputs & Outputs

| Submodel / Algorithm | Input Type | Features / Data Used | Output Type | What Is Produced |
| :--- | :--- | :--- | :--- | :--- |
| **K-Means (`k=6`)** | Standardized 9-D continuous audio vectors | `danceability`, `energy`, `loudness`, `speechiness`, `acousticness`, `instrumentalness`, `liveness`, `valence`, `tempo` | Hard cluster ID (`0..5`) | Convex centroid-based track segments + inertia |
| **Hierarchical (Ward, `k=6`)** | Standardized 9-D continuous audio vectors | Same 9 audio descriptors merged by minimum variance increase | Hard cluster ID (`0..5`) | Bottom-up variance-minimizing track clusters |
| **DBSCAN (`eps=1.6`)** | Standardized 9-D continuous audio vectors | Same 9 audio descriptors grouped by $\varepsilon$-neighborhood density | Cluster IDs + `-1` (noise) | Arbitrary-shape dense clusters + isolated outlier tracks |
| **GMM (`k=6`, full cov)** | Standardized 9-D continuous audio vectors | Same 9 audio descriptors modeled as 6 multivariate Gaussians | Hard argmax ID + soft probabilities | Elliptical overlapping track clusters |

**Key Design Choices:**
- **Euclidean Distance on Standardized Features vs. Raw Features / Cosine:** Standardizing ensures `tempo` (~120) does not overpower `[0, 1]` features (`danceability`, `valence`).
- **12,000-Track Sample:** Keeps $O(n^2)$ Ward Hierarchical clustering fast and memory-safe in Colab/local notebooks.

---

## 5. Setup & Execution

Open [walkthrough.ipynb](./walkthrough.ipynb) in Jupyter or Google Colab and run all cells top-to-bottom.
---

## 6. Key Terms & Concepts

| Concept | What It Is & Why It's Used | Common Types / Choice Used Here |
| :--- | :--- | :--- |
| **Distance Metrics in Clustering** | Defines similarity between unlabeled points; requires standardized features so large scales do not dominate. | **Euclidean** (straight-line—*used here after `StandardScaler`*), **Manhattan** ($L_1$), **Cosine** (angle/direction). |
| **Linkage Criteria** | Determines how distance between two clusters is measured during hierarchical merging. | **Single** (nearest pair), **Complete** (farthest pair), **Average**, **Ward** (minimum variance increase—*used here*). |
| **Expectation–Maximization (EM)** | Iterative two-step optimization (assign soft probabilities, then update parameters) used to fit probabilistic latent models. | **E-Step** (responsibilities $\gamma_{ik}$), **M-Step** (update $\pi_k, \mu_k, \Sigma_k$ in **GMM**). |
| **GMM Covariance Types** | Controls the geometric shape and orientation allowed for Gaussian clusters. | **Spherical** (circles), **Diagonal** (axis-aligned ellipses), **Tied** (shared shape), **Full** (arbitrary ellipses—*used here*). |
| **Internal Validation Indices** | Evaluates cluster compactness and separation without ground-truth labels. | **Inertia / Elbow** (WCSS), **Silhouette** ($\in [-1, 1]$, higher better), **Davies–Bouldin** (lower better), **Calinski–Harabasz** (higher better). |
