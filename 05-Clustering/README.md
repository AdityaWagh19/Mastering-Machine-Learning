# 05-Clustering: Spotify Audio DNA Segmentation

End-to-end unsupervised clustering comparison on the **Spotify Tracks Dataset** (`114,000` tracks across 125 genres).

---

## 1. Dataset Card

| Property | Detail |
| :--- | :--- |
| **Source** | Kaggle â€” [`maharshipandya/spotify-tracks-dataset`](https://www.kaggle.com/datasets/maharshipandya/spotify-tracks-dataset) |
| **Features** | 9 continuous audio descriptors (`danceability`, `energy`, `loudness`, `speechiness`, `acousticness`, `instrumentalness`, `liveness`, `valence`, `tempo`) |

---

## 2. Theoretical Foundations

- **K-Means (Centroid Partitioning):** Minimizes within-cluster sum of squares (inertia) $J = \sum_{k=1}^K \sum_{x_i \in C_k} \|x_i - \mu_k\|_2^2$ via Lloyd's alternating assignment/update steps. Assumes convex, isotropic clusters of similar scale.
- **Hierarchical Clustering (Ward Linkage):** Builds a dendrogram bottom-up by merging the pair of clusters $(A, B)$ that yields the smallest increase in total within-cluster variance:
  $$\Delta(A, B) = \frac{|A||B|}{|A|+|B|}\|\mu_A - \mu_B\|_2^2$$
- **DBSCAN (Density-Based):** Groups points within $\varepsilon$-neighborhoods containing at least `min_samples` neighbors (core points), discovering non-convex shapes and labeling low-density outliers as noise (`-1`).
- **Gaussian Mixture Model (GMM):** Models data as a convex combination of $K$ multivariate Gaussians $p(x) = \sum_{k=1}^K \pi_k \mathcal{N}(x \mid \mu_k, \Sigma_k)$, fitted via Expectation-Maximization (EM) to support elliptical clusters and soft probabilistic assignments.
- **Internal Validation:** Since ground-truth cluster labels do not exist, we evaluate **Silhouette Score** ($\in [-1, 1]$, higher is better), **Davies-Bouldin Index** (lower is better), and **Calinski-Harabasz** (higher is better).

---

## 3. Pipeline Architecture

```mermaid
flowchart LR
    A["dataset.csv"] --> B["Deduplicate track_id & Select 9 Audio Features"]
    B --> C["StandardScaler (Fit on Train)"]
    C --> D["K-Means | Ward | DBSCAN | GMM"]
    D --> E["Silhouette, Davies-Bouldin, Calinski-Harabasz + 2D PCA"]
```

---

## 4. Setup & Execution

Open [walkthrough.ipynb](./walkthrough.ipynb) in Jupyter or Google Colab and run all cells top-to-bottom.
