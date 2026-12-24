# 10-Recommender-Systems: Hybrid Anime Recommendation Engine

End-to-end recommender system combining **Content-Based Filtering (TF-IDF)** and **Collaborative Filtering via Matrix Factorization (Truncated SVD)** on the **Anime Recommendations Database**.

---

## 1. Dataset Card

| Property | Detail |
| :--- | :--- |
| **Source** | Kaggle — [`CooperUnion/anime-recommendations-database`](https://www.kaggle.com/datasets/CooperUnion/anime-recommendations-database) |
| **Files** | `anime.csv` (12,294 titles) + `rating.csv` (7.8M user-anime ratings; `-1` = watched without explicit rating) |
| **Evaluation** | Held-out explicit ratings (1–10) evaluated via **RMSE** and **MAE** against a user-mean baseline |

---

## 2. Theoretical Foundations

### 2.1 Content-Based Filtering (TF-IDF + Cosine Similarity)
- **How it works:** Converts item metadata (genres, format) into **TF-IDF** vectors (up-weighting specific tags like `Mecha` and down-weighting common ones like `Comedy`) and ranks items by normalized inner product:
  $$\text{sim}(i, j) = \frac{v_i \cdot v_j}{\|v_i\|_2 \|v_j\|_2}$$
- **Advantages:** Works immediately for brand-new items with zero ratings (**no item cold-start**); transparent and easy to explain ("because you liked genres X, Y").
- **Disadvantages:** Cannot capture subtle quality or community taste beyond metadata; prone to a "filter bubble" recommending overly similar titles.
- **When to use:** New catalogs, cold-start items, or metadata-driven "More Like This" carousels.

### 2.2 Collaborative Filtering via Matrix Factorization (Truncated SVD)
- **How it works:** Mean-centers each user's ratings ($r_{ui} - \mu_u$) to remove personal rating harshness/generosity, then factors the sparse user–item matrix into $k$ latent taste dimensions:
  $$\tilde{R} \approx U_k \Sigma_k V_k^T, \quad \hat{r}_{ui} = \mu_u + u_u^T \Sigma_k v_i$$
- **Advantages:** Discovers hidden taste patterns across millions of ratings without needing item metadata; enables serendipitous cross-genre recommendations.
- **Disadvantages:** Suffers from **cold-start** for brand-new users/items with no interaction history; pure SVD treats missing entries after centering as zero residual.
- **When to use:** Personalized rating prediction and ranking once sufficient user–item interactions exist—often combined with content-based filtering in a hybrid system.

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
