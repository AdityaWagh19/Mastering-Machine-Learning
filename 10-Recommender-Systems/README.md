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

### 2.0 Overview
**Recommender systems** predict user preferences over large item catalogs from sparse interaction histories and item metadata. Modern systems typically combine **content-based filtering** (matching item attributes to handle new-item cold-start) with **collaborative filtering** (factorizing user–item interactions to uncover shared latent tastes).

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
    A["Metadata & Ratings"] --> B["Holdout Split"]
    B --> C["TF-IDF Content & Truncated SVD"]
    C --> D["RMSE, MAE & Top-K Ranking"]
```

---

## 4. Inputs & Outputs

| Submodel / Method | Input Type | Features / Data Used | Output Type | What Is Produced |
| :--- | :--- | :--- | :--- | :--- |
| **Content-Based (TF-IDF + Cosine)** | Item text metadata corpus | Anime `genre` + `type` tokens vectorized via TF-IDF | Ranked top-$K$ similar titles | Cold-start-safe recommendations ("More Like This") |
| **User-Mean Baseline** | Explicit user–item ratings (`1–10`) | Per-user historical mean rating $\mu_u$ | Predicted rating $\hat{r}_{ui} \in [1, 10]$ | Reference RMSE / MAE benchmark |
| **Truncated SVD (`k=40`)** | Mean-centered sparse rating matrix ($R - \mu_u$) | Active users ($\ge 50$ ratings) & popular anime ($\ge 100$ ratings) | Predicted rating $\hat{r}_{ui} \in [1, 10]$ | Latent-factor personalized rating predictions beating user-mean |

**Key Design Choices:**
- **Cosine Similarity vs. Euclidean Distance (TF-IDF):** Cosine measures angle/overlap regardless of how many genres a title has, avoiding bias toward long genre lists.
- **User Mean-Centering Before SVD:** Removes personal rating bias (generous vs. harsh raters) so latent factors model relative preference rather than baseline offset.

---

## 5. Setup & Execution

Open [walkthrough.ipynb](./walkthrough.ipynb) in Jupyter or Google Colab and run all cells top-to-bottom.
---

## 6. Key Terms & Concepts

| Concept | What It Is & Why It's Used | Common Types / Choice Used Here |
| :--- | :--- | :--- |
| **Feedback Types** | Distinguishes how users express preference in interaction logs. | **Explicit** (1–10 star ratings—*used here*), **Implicit** (clicks, views, `-1` watched without rating—*filtered out*). |
| **Text Vectorization** | Converts item metadata (genres, format) into numeric vectors for content similarity. | **Bag-of-Words** (raw counts), **TF-IDF** (down-weights common tags—*used here*), **Dense Embeddings**. |
| **Similarity Metrics** | Measures closeness between item metadata vectors or user preference profiles. | **Cosine Similarity** (angle, length-invariant—*used here*), **Pearson Correlation**, **Euclidean Distance**. |
| **Matrix Factorization & Cold-Start** | Addresses $>99\%$ sparse rating matrices and new-user/new-item gaps. | **Cold-Start** (solved via TF-IDF), **Filter Bubble** (over-similar recs), **User Mean-Centering** ($r_{ui} - \mu_u$), **Latent Factors & SVD** (*used here*). |
