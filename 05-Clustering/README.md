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

In **unsupervised clustering**, there are no ground-truth labels—the goal is to discover natural groupings where tracks inside a cluster are similar and tracks in different clusters are distinct. Because clustering algorithms rely on geometry and density, **standardizing all features** ($\mu=0, \sigma=1$) is essential so `tempo` (60–200) does not overpower `danceability` (0–1).

### 2.1 K-Means (Centroid Partitioning)
K-Means partitions data into $K$ clusters by minimizing within-cluster variance (inertia):
$$J = \sum_{k=1}^K \sum_{x_i \in C_k} \|x_i - \mu_k\|_2^2$$
It alternates between assigning each track to its nearest centroid and recomputing centroids. K-Means is fast and scalable, but requires choosing $K$ upfront and assumes roughly spherical, equal-sized clusters.

### 2.2 Hierarchical Clustering (Ward Linkage)
Agglomerative clustering starts with every point as its own cluster and iteratively merges the two closest clusters, forming a tree (dendrogram). **Ward linkage** merges the pair $(A, B)$ that causes the smallest increase in total within-cluster variance. Unlike K-Means, it reveals multi-scale structure, though its $O(n^2)$ memory cost makes it slower on large datasets.

### 2.3 DBSCAN (Density-Based Spatial Clustering)
DBSCAN defines clusters as dense regions separated by sparse areas. A point is a **core point** if at least `min_samples` points lie within radius $\varepsilon$. Unlike K-Means, DBSCAN does not need $K$ in advance, can find arbitrary shapes, and naturally labels isolated outlier tracks as noise (`-1`).

### 2.4 Gaussian Mixture Models (GMM)
GMM generalizes K-Means into a **soft, probabilistic** model: data is assumed to come from $K$ multivariate Gaussian distributions $p(x) = \sum_{k=1}^K \pi_k \mathcal{N}(x \mid \mu_k, \Sigma_k)$, fitted via Expectation-Maximization (EM). Allowing full covariance matrices ($\Sigma_k$) lets clusters take elliptical shapes with overlapping boundaries.

### 2.5 Internal Evaluation Metrics
Without true labels, we measure geometric quality:
- **Silhouette Score** ($\in [-1, 1]$, higher is better): compares how close a point is to its own cluster vs. the nearest neighboring cluster.
- **Davies–Bouldin Index** (lower is better): average similarity between each cluster and its closest neighbor.
- **Calinski–Harabasz Index** (higher is better): ratio of between-cluster dispersion to within-cluster dispersion.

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
