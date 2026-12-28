# 05-Clustering: Spotify Audio DNA Segmentation

Segments `12,000` deduplicated Spotify tracks using 9 standardized continuous audio features (`danceability`, `energy`, `valence`, `tempo`, etc.). Compares centroid (**K-Means**), hierarchical (**Ward**), density (**DBSCAN**), and probabilistic (**GMM**) approaches. **Headline result:** `K-Means (k=6)` leads variance-ratio separation (`CH = 1608.04`), while `DBSCAN` achieves `Silhouette = 0.5741` by isolating `3.41%` sparse tracks as noise.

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

### 2.6 Selecting $K$ & Advanced GMM Uses (BIC/AIC, Anomaly Detection)
- **Model Selection in GMM (BIC / AIC):** Silhouette favors spherical, separated blobs; for probabilistic GMMs, **BIC (Bayesian Information Criterion)** and **AIC** balance log-likelihood against parameter count to choose optimal $K$.
- **Bayesian GMM (`BayesianGaussianMixture`):** Places a Dirichlet process prior over cluster weights so irrelevant components automatically shrink toward zero—discovering effective $K$ automatically.
- **Practical Uses of Clustering:** Beyond segmentation, clustering supports **image segmentation**, **semi-supervised learning** (propagate labels from cluster centroids), and **density-based anomaly detection** (flagging points in the lowest GMM density quantile).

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

## 5. Complexity & Model Assumptions

| Algorithm | Train Time | Inference Time | Space | Key Assumption | Optimum Guarantee |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **K-Means (`k=6`)** | $O(n K d t)$ | $O(K d)$ | $O(K d)$ | Spherical, equal-variance clusters | **Local** (init-dependent) |
| **Hierarchical (Ward)** | $O(n^2 \log n)$ | No native `.predict()` | $O(n^2)$ | Variance-minimizing hierarchy | Deterministic greedy |
| **DBSCAN** | $O(n \log n)$ (spatial idx) | No native `.predict()` | $O(n)$ | Uniform cluster density $\varepsilon$ | Deterministic |
| **GMM (`k=6`, full)** | $O(n K d^2 t)$ (EM) | $O(K d^2)$ | $O(K d^2)$ | Data drawn from $K$ Gaussians | **Local** (EM likelihood) |

---

## 6. Experimental Results & Diagnostic Visualizations

Executed end-to-end on `dataset.csv` (`12,000` deduplicated tracks, `05-Clustering/walkthrough.ipynb`):

| Algorithm | Clusters | Noise (%) | Silhouette | Davies-Bouldin | Calinski-Harabasz |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **K-Means (k=6)** | 6 | 0.00% | 0.1508 | 1.8024 | **1608.04** |
| **Hierarchical (Ward)** | 6 | 0.00% | 0.1445 | 1.6315 | 1468.30 |
| **DBSCAN** | 2 | 3.41% | **0.5741** | **0.5075** | 507.84 |
| **GMM (k=6)** | 6 | 0.00% | -0.0093 | 3.3876 | 561.51 |

- **Key Takeaway:** `K-Means (k=6)` achieves the highest variance-ratio separation (`Calinski-Harabasz = 1608.04`) across 6 distinct audio partitions, whereas `DBSCAN` isolates `3.41%` sparse tracks as noise and forms 2 dense high-silhouette core regions (`0.5741`).

### Why Did X Happen?
- **Why did `DBSCAN` get the highest `Silhouette` (`0.5741`) and lowest `Davies-Bouldin` (`0.5075`)?** Because it found only `2` dense clusters (mostly one giant core + one separated outlier group) and dropped `3.41%` sparse tracks as noise—Silhouette was computed only on the remaining non-noise points.
- **Why did `GMM (full)` score negative `Silhouette` (`-0.0093`)?** Full-covariance Gaussians allow **overlapping elliptical clusters** whose shapes differ from Euclidean spheres; since Silhouette assumes tight, convex distance separation, overlapping GMM components score poorly even if their log-likelihood is strong.

### Diagnostic Visualizations

| Plot / Visual | Why We Used It | How to Interpret It | Key Takeaway |
| :--- | :--- | :--- | :--- |
| **Correlation Heatmap** (`01_eda.png`) | Shows which audio features move together before clustering. | Values near `+1` (red) move together; near `-1` (blue) move opposite; `0` means unrelated. | `energy` and `loudness` are strongly positive, while `acousticness` is strongly negative with `energy`. |
| **2D PCA Scatter Plots** (`02_eval.png`) | Projects 9-D audio features into 2D so we can visually inspect cluster shapes. | Each dot is a track colored by its cluster ID; cleaner color separation = tighter groups. | `K-Means` and `Ward` form 6 balanced regions, while `DBSCAN` marks sparse outlier tracks as noise. |

![EDA Diagnostics](./outputs/01_eda.png)
![Evaluation Diagnostics](./outputs/02_eval.png)

---

## 7. Hyperparameter Guide, Limitations & Production Notes

| Knob | What Raising It Does | Effect on Clusters |
| :--- | :--- | :--- |
| **`n_clusters` (`K`)** | Forces finer partitions | Lower inertia, risk of splitting natural genres |
| **`eps` (DBSCAN)** | Expands neighborhood radius | Fewer clusters, less noise (eventually 1 giant blob) |
| **`min_samples` (DBSCAN)** | Demands denser core regions | More noise (`-1`), stricter cluster cores |
| **`covariance_type` (GMM)** | Moves `spherical -> diag -> full` | More flexible ellipses, higher overfitting risk |

- **Limitations & Next Steps:** Fixed `k=6` and `eps=1.6` were used for comparison; next steps include running an **Elbow + Silhouette sweep** for K-Means, a **BIC/AIC curve** for GMM, and a **$k$-distance plot** to tune DBSCAN's `eps`.

---

## 8. Interview / Viva Q&A

1. **Why is K-Means considered a special case of GMM?**
   K-Means is equivalent to a GMM with spherical, equal-variance, equal-weight Gaussians and hard (deterministic) E-step assignments.
2. **Why can `DBSCAN`'s Silhouette score be misleading when compared to `K-Means`?**
   DBSCAN drops sparse noise points (`-1`) before scoring and produced only 2 clusters instead of 6, inflating Silhouette relative to full 6-cluster partitions.
3. **Why did we sample `12,000` tracks instead of all `114,000`?**
   Ward agglomerative clustering stores an $O(n^2)$ pairwise distance matrix—`114k` rows would require tens of gigabytes of RAM.
4. **How would you choose $K$ in GMM vs. K-Means?**
   Use the Elbow/Silhouette method for K-Means, and **BIC/AIC** (penalized log-likelihood) or **Bayesian GMM** for Gaussian Mixtures.
5. **Why must features be standardized before clustering?**
   Otherwise `tempo` (~60–200) dominates Euclidean distance over `[0, 1]` features like `danceability` and `valence`.

### General Topic Interview Questions

1. **What is `K-Means++` and how does it improve standard K-Means?**
   Standard K-Means initializes centroids randomly (risking poor local minima). K-Means++ spreads initial centroids out by picking each new centroid with probability proportional to squared distance from the nearest existing centroid.
2. **When does DBSCAN fail?**
   When clusters have **widely varying densities** (one global `eps`/`min_samples` cannot fit both dense and sparse groups) or in very high dimensions where distances lose contrast.
3. **Explain the difference between K-Means and GMM.**
   K-Means performs **hard** clustering using Euclidean distance (spherical clusters). GMM performs **soft/probabilistic** clustering using covariance matrices (supports elliptical overlapping clusters).
4. **Explain the E-step and M-step of EM in GMM.**
   **E-step:** compute posterior probabilities (responsibilities) that each point belongs to each Gaussian. **M-step:** update weights, means, and covariances to maximize expected log-likelihood.
5. **How do you evaluate clustering without ground-truth labels?**
   Use internal metrics: **Elbow / Inertia (WCSS)**, **Silhouette Score** (`-1` to `+1`, higher better), **Davies–Bouldin** (lower better), and **Calinski–Harabasz** (higher better).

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
      <td rowspan="3"><strong>Distance Metrics</strong></td>
      <td><strong>Euclidean</strong> <em>(used)</em></td>
      <td>Straight-line L₂ distance; requires standardized features so <code>tempo</code> doesn't dominate.</td>
    </tr>
    <tr>
      <td><strong>Manhattan</strong> (L₁)</td>
      <td>Axis-aligned sum of differences; slightly more robust to single-feature outliers.</td>
    </tr>
    <tr>
      <td><strong>Cosine</strong></td>
      <td>Measures angle between vectors; ignores magnitude (useful for text/embeddings).</td>
    </tr>
    <tr>
      <td rowspan="4"><strong>Linkage Criteria</strong></td>
      <td><strong>Single Linkage</strong></td>
      <td>Distance between closest pair of points; prone to elongated "chaining".</td>
    </tr>
    <tr>
      <td><strong>Complete Linkage</strong></td>
      <td>Distance between farthest pair; favors compact, equal-diameter clusters.</td>
    </tr>
    <tr>
      <td><strong>Average Linkage</strong></td>
      <td>Mean pairwise distance between clusters; balances single and complete.</td>
    </tr>
    <tr>
      <td><strong>Ward Linkage</strong> <em>(used)</em></td>
      <td>Merges pairs minimizing total within-cluster variance increase.</td>
    </tr>
    <tr>
      <td rowspan="3"><strong>EM & Covariance (GMM)</strong></td>
      <td><strong>E-Step / M-Step</strong></td>
      <td>Alternates assigning soft cluster probabilities (E) and updating Gaussian parameters (M).</td>
    </tr>
    <tr>
      <td><strong>Spherical / Diagonal</strong></td>
      <td>Restricts clusters to circles or axis-aligned ellipses (fewer parameters).</td>
    </tr>
    <tr>
      <td><strong>Full Covariance</strong> <em>(used)</em></td>
      <td>Allows each cluster its own arbitrary elliptical orientation.</td>
    </tr>
    <tr>
      <td rowspan="3"><strong>Internal Metrics</strong></td>
      <td><strong>Inertia (WCSS)</strong></td>
      <td>Sum of squared distances to centroids; plotted in Elbow curves (lower = tighter).</td>
    </tr>
    <tr>
      <td><strong>Silhouette Score</strong></td>
      <td>Cohesion vs. nearest-cluster separation (∈ [−1, 1], higher = better).</td>
    </tr>
    <tr>
      <td><strong>Davies–Bouldin / Calinski–Harabasz</strong></td>
      <td>Cluster overlap ratio (lower = better) and dispersion ratio (higher = better).</td>
    </tr>
    <tr>
      <td><strong>GMM Selection</strong></td>
      <td><strong>BIC / AIC</strong></td>
      <td>Information criteria balancing log-likelihood against model complexity to pick K.</td>
    </tr>
    <tr>
      <td><strong>GMM Selection</strong></td>
      <td><strong>Bayesian GMM</strong></td>
      <td>Uses a Dirichlet process prior to automatically shrink unused cluster weights to zero.</td>
    </tr>
    <tr>
      <td><strong>Clustering Uses</strong></td>
      <td><strong>Semi-Supervised / Anomaly</strong></td>
      <td>Propagate labels from centroids or flag lowest-density GMM points as anomalies.</td>
    </tr>
  </tbody>
</table>

---

## 10. Setup & Execution

Open [walkthrough.ipynb](./walkthrough.ipynb) in Jupyter or Google Colab and run all cells top-to-bottom.
