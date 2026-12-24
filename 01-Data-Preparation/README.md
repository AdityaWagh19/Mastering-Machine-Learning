# 01-Data-Preparation: Hotel Booking Cancellation Pipeline

An end-to-end, leakage-free data preparation and class-imbalance benchmark on the **Hotel Booking Demand** dataset (`119,390` bookings).

---

## 1. Dataset Card

| Property | Detail |
| :--- | :--- |
| **Source** | Kaggle â€” [`jessemostipak/hotel-booking-demand`](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand) |
| **Dimensions** | 119,390 rows Ã— 32 columns (`hotel_bookings.csv`) |
| **Target** | `is_canceled` (`1` = canceled ~37.0%, `0` = not canceled ~63.0%) |
| **Key Challenges** | Informative missingness (`agent`, `company`), impossible zero-guest records, extreme `adr` outliers, post-outcome target leakage (`reservation_status`), high-cardinality `country` |

---

## 2. Theoretical Foundations

### 2.1 Rubin's Missing-Data Taxonomy & Informative Missingness
Missing values arise from three distinct statistical mechanisms:
- **MCAR (Missing Completely at Random):** $P(M \mid X_{\text{obs}}, X_{\text{miss}}) = P(M)$. Dropping or simple-imputing introduces no bias (e.g., occasional missing `children` count $\rightarrow 0$).
- **MAR (Missing at Random):** $P(M \mid X_{\text{obs}}, X_{\text{miss}}) = P(M \mid X_{\text{obs}})$. Multivariate or group-conditional imputation can recover the conditional distribution.
- **MNAR / Informative Missingness:** The missingness indicator $M$ itself carries predictive signal about the target. In hotel reservation systems, `NULL` in `agent` or `company` denotes a direct booking rather than a travel-agency or corporate reservation. Materializing binary flags (`has_agent`, `has_company`) *prior* to imputation preserves this structural signal.

### 2.2 Target Leakage & Splitting Order
**Target leakage** occurs when features unavailable at inference timeâ€”or statistics computed across the full datasetâ€”enter training.
- **Feature Leakage:** `reservation_status` (`Canceled`, `Check-Out`, `No-Show`) and `reservation_status_date` are recorded *after* the outcome occurs; including them yields near-perfect offline scores that fail completely in production.
- **Preprocessing Leakage:** Fitting scalers, imputers, rare-category vocabularies, or resamplers *before* `train_test_split` leaks test-set moments and synthetic neighbors into training folds. All transformers must fit strictly on $\mathcal{D}_{\text{train}}$.

### 2.3 Robust Scaling
When features contain heavy-tailed outliers (e.g., `lead_time`, `adr`), standard $z$-score normalization ($\mu, \sigma$) is distorted by extreme values. **Robust Scaling** centers by the median $Q_2$ and scales by the interquartile range:
$$x_{\text{scaled}} = \frac{x - Q_2(x)}{Q_3(x) - Q_1(x)}$$

### 2.4 Leakage-Free Class Imbalance Handling
Under class skew, accuracy is dominated by the majority class. **Precision-Recall AUC (PR-AUC)** is preferred over ROC-AUC because it evaluates precision directly against recall on the minority positive class.
- **Class Weighting:** Reweights the binary cross-entropy loss by inverse class frequency $w_c = \frac{N}{2 N_c}$.
- **SMOTE (Synthetic Minority Over-sampling Technique):** Synthesizes new minority examples along the line segment between $x_i$ and a $k$-nearest minority neighbor $x_{\text{nn}}$:
  $$x_{\text{new}} = x_i + \lambda (x_{\text{nn}} - x_i), \quad \lambda \sim \mathcal{U}(0, 1)$$
  Wrapping SMOTE inside `imblearn.pipeline.Pipeline` guarantees synthetic points are generated *only* from training folds.

---

## 3. Pipeline Architecture

```mermaid
flowchart TD
    A["Raw CSV (119,390 x 32)"] --> B["EDA & Integrity Audit"]
    B --> C["Deduplicate, Remove 0-Guest Rows & Drop reservation_status* Leakage"]
    C --> D["Stratified 80/20 Train-Test Split"]
    D --> E["Train-Only Top-15 Country Vocab + Domain Feature Engineering"]
    E --> F["Baseline | Class-Weighted | SMOTE (in Pipeline) | Undersampling"]
    F --> G["Evaluate PR-AUC, ROC-AUC, F1, Balanced Accuracy"]
```

---

## 4. Setup & Execution

Open [walkthrough.ipynb](./walkthrough.ipynb) in Jupyter or Google Colab and run all cells top-to-bottom (installs dependencies via `requirements.txt` if running locally).
