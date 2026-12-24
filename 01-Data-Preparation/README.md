# 01-Data-Preparation: Hotel Booking Cancellation Pipeline

An end-to-end, leakage-free data preparation and class-imbalance benchmark on the **Hotel Booking Demand** dataset (`119,390` bookings).

---

## 1. Dataset Card

| Property | Detail |
| :--- | :--- |
| **Source** | Kaggle — [`jessemostipak/hotel-booking-demand`](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand) |
| **Dimensions** | 119,390 rows × 32 columns (`hotel_bookings.csv`) |
| **Target** | `is_canceled` (`1` = canceled ~37.0%, `0` = not canceled ~63.0%) |
| **Key Challenges** | Informative missingness (`agent`, `company`), impossible zero-guest records, extreme `adr` outliers, post-outcome target leakage (`reservation_status`), high-cardinality `country` |

---

## 2. Theoretical Foundations

In applied machine learning, model performance is often bounded more by **data quality and experimental hygiene** than by algorithm choice. This module covers four foundational principles of tabular data preparation:

### 2.1 Understanding Missing Data (Rubin's Taxonomy)
Before filling in blank cells, we ask *why* a value is missing:
- **MCAR (Missing Completely at Random):** The missingness has no relationship with any data—observed or unobserved (for example, a rare clerical omission in `children`). Simple imputation (such as `0` or the median) is safe.
- **MAR (Missing at Random):** The missingness can be explained by other observed columns (for example, `reviews_per_month` is missing when `number_of_reviews == 0`).
- **MNAR / Informative Missingness:** The fact that a value is missing is itself a meaningful signal. In hotel booking logs, a `NULL` in `agent` or `company` means the customer booked directly rather than through a travel agency or corporate account. If we blindly impute `0`, the model loses the distinction between "no agent" and an ID. Creating binary indicator flags (`has_agent`, `has_company`) *before* imputation preserves that information.

### 2.2 Target Leakage & Splitting Order
**Target leakage** happens when information from the future—or statistics from the test set—sneaks into training:
- **Post-Outcome Leakage:** Columns like `reservation_status` (`Canceled`, `Check-Out`) are recorded *after* the guest arrives or cancels. Keeping them produces near-100% accuracy in notebooks that collapses completely in production.
- **Preprocessing Leakage:** If you compute a scaler's mean/IQR, a rare-category list, or synthetic SMOTE points on the entire dataset before splitting, knowledge of the test distribution leaks into training. **Golden rule:** split first, then `fit` every transformer strictly on `X_train`.

### 2.3 Robust Scaling vs. Standard Scaling
Standard scaling ($z = \frac{x - \mu}{\sigma}$) is sensitive to extreme outliers because a single erroneous value (such as `adr = 5400`) inflates $\mu$ and $\sigma$, squashing normal observations into a narrow band. **Robust Scaling** uses order statistics—the median ($Q_2$) and interquartile range ($Q_3 - Q_1$):
$$x_{\text{scaled}} = \frac{x - Q_2(x)}{Q_3(x) - Q_1(x)}$$
This keeps typical bookings well-spaced even when heavy tails exist.

### 2.4 Class Imbalance & Leakage-Free Resampling
When one class is rarer than the other, standard accuracy rewards predicting the majority class. Instead, we track **PR-AUC** (Precision–Recall Area Under Curve) and **Balanced Accuracy**, which directly measure how well the model catches the minority class without raising excessive false alarms.
- **Class Weighting:** Penalizes mistakes on the minority class more heavily during training without altering the data.
- **SMOTE (Synthetic Minority Over-sampling Technique):** Creates new minority examples by interpolating between an existing minority point $x_i$ and one of its $k$-nearest minority neighbors $x_{\text{nn}}$:
  $$x_{\text{new}} = x_i + \lambda(x_{\text{nn}} - x_i), \quad \lambda \in [0, 1]$$
  Wrapping SMOTE inside `imblearn.pipeline.Pipeline` ensures synthetic samples are only ever created from training folds.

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

Open [walkthrough.ipynb](./walkthrough.ipynb) in Jupyter or Google Colab and run all cells top-to-bottom.
