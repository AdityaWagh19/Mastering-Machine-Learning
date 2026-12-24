# 10-Recommender-Systems: Hybrid Anime Recommendation Engine

End-to-end recommender system combining **Content-Based Filtering (TF-IDF)** and **Collaborative Filtering via Matrix Factorization (Truncated SVD)** on the **Anime Recommendations Database**.

---

## 1. Dataset Card

| Property | Detail |
| :--- | :--- |
| **Source** | Kaggle â€” [`CooperUnion/anime-recommendations-database`](https://www.kaggle.com/datasets/CooperUnion/anime-recommendations-database) |
| **Files** | `anime.csv` (12,294 titles) + `rating.csv` (7.8M user-anime ratings; `-1` = watched without explicit rating) |
| **Evaluation** | Held-out explicit ratings (1â€“10) evaluated via **RMSE** and **MAE** against a user-mean baseline |

---

## 2. Theoretical Foundations

- **Content-Based Filtering (TF-IDF + Cosine Similarity):** Represents item metadata (genres, format) as sparse TF-IDF vectors $v_i$ and ranks items by normalized inner product:
  $$\text{sim}(i, j) = \frac{v_i \cdot v_j}{\|v_i\|_2 \|v_j\|_2}$$
  Solves the **new-item cold-start** problem without requiring user interaction history, but cannot capture cross-genre serendipity.
- **Matrix Factorization (Truncated SVD):** Models the sparse userâ€“item interaction matrix $R \in \mathbb{R}^{|U| \times |I|}$ in a $k$-dimensional latent preference space. Mean-centering each user's ratings ($r_{ui} - \mu_u$) removes individual rating-scale bias before computing the rank-$k$ decomposition:
  $$\tilde{R} \approx U_k \Sigma_k V_k^T, \quad \hat{r}_{ui} = \mu_u + u_u^T \Sigma_k v_i$$

---

## 3. Pipeline Architecture

```mermaid
flowchart LR
    A["anime.csv + rating.csv"] --> B["Filter Explicit Ratings (>0) & Active Users/Items"]
    B --> C["80/20 Train-Test Split"]
    C --> D1["TF-IDF Content Similarity"]
    C --> D2["Mean-Centered Sparse Matrix -> Truncated SVD (k=40)"]
    D1 --> E["Top-K Content Recs + Rating RMSE / MAE vs User-Mean Baseline"]
    D2 --> E
```

---

## 4. Setup & Execution

Open [walkthrough.ipynb](./walkthrough.ipynb) in Jupyter or Google Colab and run all cells top-to-bottom.
