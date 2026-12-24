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

Recommender systems predict what a user will enjoy next from sparse interaction history. There are two complementary paradigms:

### 2.1 Content-Based Filtering (TF-IDF + Cosine Similarity)
Content-based recommenders match items using their metadata (genres, format) without needing other users' ratings. We convert each anime's genre tags into **TF-IDF** vectors (down-weighting ubiquitous tags like `Comedy` and up-weighting specific tags like `Mecha`) and rank candidates by **Cosine Similarity**:
$$\text{sim}(i, j) = \frac{v_i \cdot v_j}{\|v_i\|_2 \|v_j\|_2}$$
- *Strength:* Works immediately for brand-new titles (**no item cold-start**).
- *Limitation:* Tends to recommend very similar items ("filter bubble") rather than surprising cross-genre hits.

### 2.2 Collaborative Filtering & Matrix Factorization (Truncated SVD)
Collaborative filtering learns from the collective behavior of all users in a sparse user–item rating matrix $R \in \mathbb{R}^{|U| \times |I|}$. Because some users rate generously (averaging 8.5) while others rate harshly (averaging 6.0), we first **mean-center** each user's ratings ($r_{ui} - \mu_u$) to remove personal bias.

**Truncated SVD** factors the centered matrix into $k$ hidden ("latent") taste dimensions (such as preference for dark thrillers, slice-of-life, or long-running shonen):
$$\tilde{R} \approx U_k \Sigma_k V_k^T, \quad \hat{r}_{ui} = \mu_u + u_u^T \Sigma_k v_i$$
This captures subtle taste patterns across millions of ratings that genre tags alone cannot express.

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
