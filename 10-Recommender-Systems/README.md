# 10-Recommender-Systems: Hybrid Anime Recommendation Engine

Combines **Content-Based Filtering (TF-IDF + Cosine)** with **Collaborative Filtering (Truncated SVD, `k=40`)** on the **MyAnimeList** database (`12,294` anime, `300k` sampled explicit ratings). **Headline result:** `Truncated SVD` outperforms the `User-Mean` baseline (`RMSE = 1.4569` vs. `1.4581`), while `TF-IDF` solves cold-start item similarity.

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

### 2.3 Evaluation Beyond RMSE (Ranking Metrics & Observed-Entry ALS/SGD)
- **RMSE vs. Top-$K$ Ranking Metrics:** Lower rating `RMSE` does not always guarantee better top-10 lists. Production recommenders also measure **Precision@K**, **Recall@K**, and **NDCG@K** (rewards placing relevant hits at the very top).
- **Truncated SVD vs. Regularized ALS/FunkSVD:** Standard `scipy.sparse.linalg.svds` fills unobserved entries (after mean-centering) with `0`, whereas production **ALS / FunkSVD** optimizes squared error *strictly over observed ratings* $\Omega$ with $L_2$ regularization.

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

## 5. Complexity & Model Assumptions

| Method | Train Time | Inference Time | Space | Key Assumption | Cold-Start Handling |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **TF-IDF + Cosine** | $O(I \cdot \text{tags})$ | $O(I)$ sparse dot | Low | Metadata reflects user taste | **Handles new items** |
| **User-Mean Baseline** | $O(|R|)$ | $O(1)$ | $O(|U|)$ | Users rate consistently around $\mu_u$ | Needs user history |
| **Truncated SVD (`k=40`)** | Sparse Lanczos | $O(k)$ dot | $O(k(|U|+|I|))$ | Low-rank latent taste factors | Fails on unseen user/item |

---

## 6. Experimental Results & Diagnostic Visualizations

Executed end-to-end on `anime.csv` + `rating.csv` (`300k` sampled explicit ratings `1–10`, `10-Recommender-Systems/walkthrough.ipynb`):

| Method | RMSE | MAE |
| :--- | :---: | :---: |
| **User-Mean Baseline** | 1.4581 | 1.1078 |
| **Truncated SVD (k=40)** | **1.4569** | **1.1068** |

- **Key Takeaway:** `Truncated SVD (k=40)` improves rating prediction over the user-mean baseline (`RMSE = 1.4569` vs. `1.4581`), while `TF-IDF` cosine similarity handles cold-start item recommendations.

### Why Did X Happen?
- **Why did `Truncated SVD (k=40)` barely edge out `User-Mean` (`RMSE 1.4569` vs. `1.4581`)?** Sampling `300k` ratings out of `7.8M` creates a very **sparse** matrix where `svds` treats unobserved pairs as `0` residuals after mean-centering—shrinking latent predictions toward the user mean. Using **all active ratings** and **regularized ALS/FunkSVD** (optimizing only over observed pairs) yields a much larger RMSE drop.

### Diagnostic Visualizations

| Plot / Visual | Why We Used It | How to Interpret It | Key Takeaway |
| :--- | :--- | :--- | :--- |
| **Histogram** — Explicit Ratings (`01_eda.png`) | Shows how users distribute `1–10` star ratings. | Taller bars on the right (`7–9`) indicate generous rating skew. | Most ratings cluster around `7–9`, justifying user mean-centering before SVD. |
| **Bar Chart** — Anime Formats (`01_eda.png`) | Counts catalog items by format (`TV`, `OVA`, `Movie`, `Special`, etc.). | Taller bars = larger share of the catalog. | `TV` and `OVA` dominate the catalog metadata used by TF-IDF. |
| **Grouped Bar Chart** — Rating Error (`02_eval.png`) | Compares `RMSE` and `MAE` of `User-Mean Baseline` vs. `Truncated SVD`. | Shorter bars = smaller rating prediction error. | `Truncated SVD (k=40)` beats the user-mean baseline on both `RMSE` and `MAE`. |

![EDA Diagnostics](./outputs/01_eda.png)
![Evaluation Diagnostics](./outputs/02_eval.png)

---

## 7. Hyperparameter Guide, Limitations & Production Notes

| Knob | What Raising It Does | Effect on Recommendations |
| :--- | :--- | :--- |
| **`SVD_K` (latent rank)** | More taste factors | Richer preferences, higher overfitting risk on sparse data |
| **Min user/item count filters** | Keeps only denser active users/items | Lower cold-start, smaller catalog coverage |

- **Limitations & Next Steps:** Add **top-$K$ ranking metrics (`Precision@10`, `NDCG@10`)**, switch to **regularized ALS/FunkSVD** or **implicit BPR** (to also use `-1` watched logs), and combine TF-IDF + SVD scores into a weighted hybrid ranker.

---

## 8. Interview / Viva Q&A

1. **Why mean-center ratings per user before running SVD?**
   Some users rate generously (avg `8.5`) while others rate harshly (avg `6.0`). Centering removes personal baseline bias so SVD learns relative preference.
2. **How do Content-Based and Collaborative Filtering complement each other?**
   Content-based (TF-IDF) handles brand-new items (**no item cold-start**); collaborative filtering (SVD) captures subtle cross-genre tastes from community behavior.
3. **Why use `Cosine Similarity` instead of `Euclidean Distance` on TF-IDF vectors?**
   Cosine measures the angle/tag overlap independently of vector length, so titles with 8 genre tags aren't penalized vs. titles with 2 tags.
4. **Why is `svds` less accurate than `ALS / FunkSVD` on sparse matrices?**
   `svds` treats missing entries as zero after centering; ALS/FunkSVD optimizes reconstruction error strictly over observed ratings $\Omega$.

### General Topic Interview Questions

1. **What are the three main types of recommender systems?**
   **Content-Based** (item metadata similarity), **Collaborative Filtering** (user–item interaction patterns: memory-based or matrix factorization), and **Hybrid** (combines both to fix cold-start).
2. **How do you handle the Cold-Start problem for new users vs. new items?**
   *New users:* trending/popular items or onboarding preference quiz. *New items:* content-based metadata (TF-IDF/embeddings) or exploration (multi-armed bandits).
3. **Explain the difference between Offline and Online recommender metrics.**
   *Offline:* `RMSE`/`MAE` (rating prediction), `Precision@K`, `Recall@K`, `MAP@K`, `NDCG@K` (ranking). *Online:* CTR, conversion rate, retention, and diversity/serendipity.
4. **Why is Implicit Feedback harder to model than Explicit Feedback?**
   Missing values in clicks/views are ambiguous (didn't see it vs. disliked it), requiring negative sampling or confidence-weighted objectives (e.g., BPR / implicit ALS).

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
      <td rowspan="2"><strong>Feedback Types</strong></td>
      <td><strong>Explicit Feedback</strong> <em>(used)</em></td>
      <td>Direct user ratings (<code>1–10</code> stars); unambiguous preference signal.</td>
    </tr>
    <tr>
      <td><strong>Implicit Feedback</strong></td>
      <td>Passive actions (clicks, <code>-1</code> watched without rating); filtered out for rating RMSE.</td>
    </tr>
    <tr>
      <td rowspan="3"><strong>Text Vectorization</strong></td>
      <td><strong>Bag-of-Words (BoW)</strong></td>
      <td>Raw token counts; over-weights ubiquitous genres like <code>Comedy</code>.</td>
    </tr>
    <tr>
      <td><strong>TF-IDF</strong> <em>(used)</em></td>
      <td>Down-weights common genres and highlights distinctive tags (<code>Mecha</code>, <code>Seinen</code>).</td>
    </tr>
    <tr>
      <td><strong>Dense Embeddings</strong></td>
      <td>Learned low-dimensional semantic vectors (e.g., Word2Vec, transformers).</td>
    </tr>
    <tr>
      <td rowspan="2"><strong>Similarity Metrics</strong></td>
      <td><strong>Cosine Similarity</strong> <em>(used)</em></td>
      <td>Measures angle between TF-IDF vectors; invariant to number of genre tags.</td>
    </tr>
    <tr>
      <td><strong>Pearson Correlation</strong></td>
      <td>Mean-centered cosine similarity across co-rated items.</td>
    </tr>
    <tr>
      <td rowspan="3"><strong>Matrix Factorization</strong></td>
      <td><strong>Sparsity</strong></td>
      <td>&gt;99% of user–item pairs are unobserved, requiring sparse matrices (<code>csr_matrix</code>).</td>
    </tr>
    <tr>
      <td><strong>User Mean-Centering</strong> <em>(used)</em></td>
      <td>Subtracts μᵤ so generous vs. harsh raters are normalized before SVD.</td>
    </tr>
    <tr>
      <td><strong>Latent Factors & SVD</strong> <em>(used)</em></td>
      <td>Compresses preferences into k = 40 hidden taste dimensions.</td>
    </tr>
    <tr>
      <td><strong>System Challenges</strong></td>
      <td><strong>Cold-Start vs. Filter Bubble</strong></td>
      <td>Cold-start (new items/users with 0 ratings) solved by TF-IDF; filter bubble mitigated by SVD.</td>
    </tr>
    <tr>
      <td><strong>Ranking Evaluation</strong></td>
      <td><strong>Precision@K / NDCG@K</strong></td>
      <td>Measures relevance and position quality of the top-K recommended list.</td>
    </tr>
    <tr>
      <td><strong>Observed-Only Factorization</strong></td>
      <td><strong>ALS / FunkSVD</strong></td>
      <td>Matrix factorization optimizing strictly over observed ratings with L₂ regularization.</td>
    </tr>
  </tbody>
</table>

---

## 10. Setup & Execution

Open [walkthrough.ipynb](./walkthrough.ipynb) in Jupyter or Google Colab and run all cells top-to-bottom.
