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
  </tbody>
</table>

---

## 7. Experimental Results

Executed end-to-end on `anime.csv` + `rating.csv` (`300k` sampled explicit ratings `1–10`, `10-Recommender-Systems/walkthrough.ipynb`):

| Method | RMSE | MAE |
| :--- | :---: | :---: |
| **User-Mean Baseline** | 1.4581 | 1.1078 |
| **Truncated SVD (k=40)** | **1.4569** | **1.1068** |

- **Key Takeaway:** `Truncated SVD (k=40)` improves rating prediction over the user-mean baseline (`RMSE = 1.4569` vs. `1.4581`), while `TF-IDF` cosine similarity handles cold-start item recommendations.

### Diagnostic Visualizations

| Plot / Visual | Why We Used It | How to Interpret It | Key Takeaway |
| :--- | :--- | :--- | :--- |
| **Histogram** — Explicit Ratings (`01_eda.png`) | Shows how users distribute `1–10` star ratings. | Taller bars on the right (`7–9`) indicate generous rating skew. | Most ratings cluster around `7–9`, justifying user mean-centering before SVD. |
| **Bar Chart** — Anime Formats (`01_eda.png`) | Counts catalog items by format (`TV`, `OVA`, `Movie`, `Special`, etc.). | Taller bars = larger share of the catalog. | `TV` and `OVA` dominate the catalog metadata used by TF-IDF. |
| **Grouped Bar Chart** — Rating Error (`02_eval.png`) | Compares `RMSE` and `MAE` of `User-Mean Baseline` vs. `Truncated SVD`. | Shorter bars = smaller rating prediction error. | `Truncated SVD (k=40)` beats the user-mean baseline on both `RMSE` and `MAE`. |

![EDA Diagnostics](./outputs/01_eda.png)
![Evaluation Diagnostics](./outputs/02_eval.png)
