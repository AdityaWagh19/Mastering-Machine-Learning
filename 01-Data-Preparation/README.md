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

### 2.0 Overview
**Data preparation** is the process of transforming raw, messy operational records into a clean, leakage-free numerical representation suitable for statistical learning. Real-world datasets routinely contain missing entries, duplicate logs, measurement errors, skewed scales, and imbalanced target classes. Sound data preparation ensures that every transformation—imputation, encoding, scaling, and resampling—is learned strictly from the training distribution so evaluation metrics remain an honest estimate of generalization.

### 2.1 Missing Data Handling & Informative Missingness
- **How it works:** Missingness is classified under Rubin's taxonomy as **MCAR** (completely random, e.g., `children`), **MAR** (explained by other columns), or **MNAR / Informative** (missingness itself carries signal—e.g., `NULL` in `agent`/`company` means a direct booking). We materialize binary flags (`has_agent`, `has_company`) *before* imputing `0`.
- **Advantages:** Preserves structural business signal instead of silently conflating "missing" with a real ID; prevents row deletion bias.
- **Disadvantages:** Adds extra binary columns; if missingness mechanisms change in production (e.g., a new booking portal logs IDs differently), the flag distribution shifts.
- **When to use:** Whenever `NULL` represents a meaningful state (e.g., "not applicable" or "no account") rather than random sensor dropout.

### 2.2 Target Leakage & Train-First Splitting
- **How it works:** Removes post-outcome columns (`reservation_status`, `reservation_status_date`) upfront and performs `train_test_split` *before* fitting imputers, scalers, or rare-category vocabularies (`top_15` countries).
- **Advantages:** Guarantees test metrics reflect real-world deployment performance rather than memorized future outcomes or test-set statistics.
- **Disadvantages:** Slightly more boilerplate code (wrapping transformers in `Pipeline`/`ColumnTransformer` instead of transforming the full DataFrame).
- **When to use:** Always—mandatory for every supervised ML pipeline.

### 2.3 Robust Scaling
- **How it works:** Centers each numeric feature by its median ($Q_2$) and divides by its interquartile range ($Q_3 - Q_1$):
  $$x_{\text{scaled}} = \frac{x - Q_2(x)}{Q_3(x) - Q_1(x)}$$
- **Advantages:** Resistant to extreme outliers (like `adr = 5400` or extreme `lead_time`) that distort the mean and standard deviation in `StandardScaler`.
- **Disadvantages:** Does not bound values to a fixed `[0, 1]` range; less effective if features are strictly bounded or bimodal.
- **When to use:** Tabular datasets with heavy-tailed numeric columns and pricing/duration anomalies.

### 2.4 Imbalance Strategies: Class Weighting vs. SMOTE vs. Undersampling
- **Class Weighting (`class_weight='balanced'`):**
  - *How it works:* Multiplies the loss of each class by $w_c = \frac{N}{2 N_c}$ so minority errors cost more.
  - *Pros:* Zero synthetic data, fast, no extra memory. *Cons:* Can over-predict the minority class if probabilities aren't calibrated afterward.
- **SMOTE (Synthetic Minority Over-sampling Technique):**
  - *How it works:* Generates synthetic minority points along line segments between a point $x_i$ and one of its $k$-nearest minority neighbors: $x_{\text{new}} = x_i + \lambda(x_{\text{nn}} - x_i)$. Wrapped inside `imblearn.pipeline.Pipeline` so it only runs on training folds.
  - *Pros:* Gives classifiers smoother minority decision regions than exact duplication. *Cons:* Can synthesize noisy points in overlapping class regions or high dimensions; slower training.
- **Random Undersampling:**
  - *How it works:* Randomly drops majority-class rows until classes are balanced.
  - *Pros:* Very fast training on massive datasets. *Cons:* Discards potentially useful majority-class information.

---

## 3. Pipeline Architecture

```mermaid
flowchart LR
    A["Raw Dataset"] --> B["Exploratory Audit"]
    B --> C["Leakage Removal"]
    C --> D["Stratified Split"]
    D --> E["Train-Fit Transforms"]
    E --> F["Resampling Comparison"]
    F --> G["PR-AUC Evaluation"]
```

---

## 4. Inputs & Outputs

| Submodel / Strategy | Input Type | Features / Data Used | Output Type | What Is Produced |
| :--- | :--- | :--- | :--- | :--- |
| **Baseline (Logistic Regression)** | Cleaned, Robust-scaled numeric + One-Hot categoricals | Lead time, ADR, guests, nights, `has_agent`, `has_company`, `prev_cancel_ratio`, top-15 country | Binary label (`0/1`) + probability | Baseline cancellation risk without resampling (`best_prep_pipeline.joblib` if best) |
| **Class-Weighted Logistic** | Same scaled & encoded train matrix + inverse class weights | Same features; minority class mistakes weighted higher | Binary label (`0/1`) + probability | Recall-boosted predictions without generating synthetic rows |
| **SMOTE (Inside Pipeline)** | Same matrix; synthetic minority interpolation on train folds only | Same features + convex combinations of $k$-NN minority pairs | Binary label (`0/1`) + probability | Smoothed minority boundary evaluated via PR-AUC & F1 |
| **Random Undersampling** | Majority class downsampled to match minority count | Balanced subset of training rows | Binary label (`0/1`) + probability | Fast baseline trading majority-class coverage for class balance |

**Key Design Choices:**
- **RobustScaler vs. StandardScaler / MinMaxScaler:** Chosen because `adr` and `lead_time` have extreme outliers; median/IQR scaling prevents a few luxury or erroneous bookings from compressing normal rows.
- **PR-AUC vs. Accuracy:** Under ~37% cancellation skew, PR-AUC directly measures minority precision–recall trade-offs instead of rewarding majority-class accuracy.
- **SMOTE Inside `imblearn.pipeline.Pipeline`:** Resampling before splitting or outside CV leaks synthetic neighbors into validation folds.

---

## 5. Setup & Execution

Open [walkthrough.ipynb](./walkthrough.ipynb) in Jupyter or Google Colab and run all cells top-to-bottom.
---

## 6. Key Terms & Concepts

| Concept | What It Is & Why It's Used | Common Types / Choice Used Here |
| :--- | :--- | :--- |
| **Missing-Data Mechanisms** | Describes *why* values are absent in a dataset so imputation does not introduce bias. | **MCAR** (purely random), **MAR** (depends on observed features), **MNAR** (informative missingness—*preserved via `has_agent`/`has_company` flags*). |
| **Feature Scaling** | Rescales numeric features to comparable ranges so large-magnitude columns do not dominate optimization or distances. | **StandardScaler** (mean/std), **MinMaxScaler** (`[0, 1]`), **RobustScaler** (median/IQR—*used here for outlier resistance*). |
| **Categorical Encoding** | Converts text categories into numeric columns that models can process mathematically. | **Ordinal/Label** (ordered integers), **Target** (mean target per category), **One-Hot** (binary indicator columns—*used here for nominal categories*). |
| **Data Splitting** | Partitions data into separate train and test subsets to measure out-of-sample generalization. | **Random**, **Group** (by entity), **Chronological** (time), **Stratified** (preserves class ratios—*used here*). |
| **Data Leakage** | Occurs when future outcomes or test-set statistics enter training, inflating offline metrics artificially. | **Target Leakage** (post-outcome `reservation_status*` dropped) & **Preprocessing Leakage** (avoided via train-only `fit` and `imblearn` Pipeline). |
| **Imbalanced Evaluation Metrics** | Measures minority-class detection accurately when one class is much rarer than the other. | **Accuracy** (misleading under skew), **F1-Score**, **ROC-AUC**, **Balanced Accuracy**, **PR-AUC** (*primary metric here*). |
