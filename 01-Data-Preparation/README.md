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
      <td rowspan="3"><strong>Missing-Data Mechanisms</strong></td>
      <td><strong>MCAR</strong> (Missing Completely at Random)</td>
      <td>Missingness is purely random and unrelated to any data; simple imputation introduces no bias.</td>
    </tr>
    <tr>
      <td><strong>MAR</strong> (Missing at Random)</td>
      <td>Missingness is explained by other observed columns; recoverable via conditional imputation.</td>
    </tr>
    <tr>
      <td><strong>MNAR</strong> <em>(used)</em></td>
      <td>Missingness itself carries signal (e.g., <code>NULL</code> agent = direct booking); preserved via binary flags.</td>
    </tr>
    <tr>
      <td rowspan="3"><strong>Feature Scaling</strong></td>
      <td><strong>StandardScaler</strong> (<em>z</em>-score)</td>
      <td>Centers at mean 0 and std 1; sensitive to extreme outliers.</td>
    </tr>
    <tr>
      <td><strong>MinMaxScaler</strong></td>
      <td>Rescales features into <code>[0, 1]</code>; compresses normal values when outliers exist.</td>
    </tr>
    <tr>
      <td><strong>RobustScaler</strong> <em>(used)</em></td>
      <td>Centers by median and scales by IQR (Q₃ − Q₁); resistant to heavy-tailed <code>adr</code>/<code>lead_time</code>.</td>
    </tr>
    <tr>
      <td rowspan="3"><strong>Categorical Encoding</strong></td>
      <td><strong>Ordinal / Label</strong></td>
      <td>Maps categories to integers; implies an artificial order unless used with trees.</td>
    </tr>
    <tr>
      <td><strong>Target Encoding</strong></td>
      <td>Replaces categories with target mean; high leakage risk if not folded out-of-sample.</td>
    </tr>
    <tr>
      <td><strong>One-Hot</strong> <em>(used)</em></td>
      <td>Creates binary indicator columns per category; ideal for nominal features in linear models.</td>
    </tr>
    <tr>
      <td rowspan="2"><strong>Data Splitting</strong></td>
      <td><strong>Random Split</strong></td>
      <td>Samples rows uniformly; can distort class ratios on imbalanced targets.</td>
    </tr>
    <tr>
      <td><strong>Stratified Split</strong> <em>(used)</em></td>
      <td>Preserves exact class proportions in both train and test sets.</td>
    </tr>
    <tr>
      <td rowspan="2"><strong>Data Leakage</strong></td>
      <td><strong>Target Leakage</strong></td>
      <td>Using post-outcome columns (<code>reservation_status*</code>) unavailable at prediction time.</td>
    </tr>
    <tr>
      <td><strong>Preprocessing Leakage</strong></td>
      <td>Fitting scalers, vocabularies, or SMOTE before splitting; prevented via <code>Pipeline</code>.</td>
    </tr>
    <tr>
      <td rowspan="3"><strong>Imbalanced Metrics</strong></td>
      <td><strong>Accuracy</strong></td>
      <td>Overall % correct; misleading when majority class dominates.</td>
    </tr>
    <tr>
      <td><strong>PR-AUC</strong> <em>(primary)</em></td>
      <td>Area under Precision–Recall curve; focuses directly on minority-class detection.</td>
    </tr>
    <tr>
      <td><strong>Balanced Accuracy</strong></td>
      <td>Average of recall across positive and negative classes (½(TPR + TNR)).</td>
    </tr>
  </tbody>
</table>

---

## 7. Experimental Results

Executed end-to-end on `hotel_bookings.csv` (`119,390 × 32` raw rows, `01-Data-Preparation/walkthrough.ipynb`):

| Strategy | PR-AUC | ROC-AUC | F1 (thr = 0.5) | Balanced Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline (No Resampling)** | **0.7002** | **0.8544** | 0.5811 | 0.7080 |
| **Class-Weighted** | 0.6918 | 0.8538 | 0.6454 | 0.7721 |
| **SMOTE (Inside Pipeline)** | 0.6925 | 0.8539 | **0.6460** | 0.7717 |
| **Random Undersampling** | 0.6913 | 0.8538 | 0.6456 | **0.7725** |

- **Key Takeaway:** Baseline Logistic Regression achieves the highest ranking score (`PR-AUC = 0.7002`), whereas **SMOTE**, **Class-Weighted**, and **Undersampling** shift the decision boundary at threshold `0.5`, lifting **F1** from `0.5811` to `~0.6460` and **Balanced Accuracy** from `0.7080` to `~0.7725`.

### Diagnostic Visualizations

| Plot / Visual | Why We Used It | How to Interpret It | Key Takeaway |
| :--- | :--- | :--- | :--- |
| **Horizontal Bar Chart** — Missingness (`01_eda.png`) | Quickly spots which columns have missing values and how severe they are. | Longer bars mean a higher % of blank cells. | `company` (~94%) and `agent` (~14%) are mostly blank because direct bookings have no agent/company. |
| **Bar Chart** — Target Imbalance (`01_eda.png`) | Checks if canceled and non-canceled bookings are balanced before modeling. | Compares raw row counts of `0` vs. `1`. | ~37% canceled vs. ~63% kept—imbalanced enough that raw accuracy would be misleading. |
| **Boxplot** — Lead Time (`01_eda.png`) | Compares how early people book for canceled vs. kept stays and exposes outliers. | The box shows the middle 50% of days; the center line is the median; dots above the whiskers are extreme outliers. | Canceled bookings have a higher median lead time and long outlier tails, justifying `RobustScaler`. |
| **Precision–Recall Curve** (`02_eval.png`) | Shows how well each strategy catches cancellations without false alarms across all thresholds. | Curves closer to the top-right corner are better; `AP` summarizes the area under the curve. | All 4 strategies rank similarly (`AP ~0.69–0.70`), with Baseline slightly highest. |
| **Confusion Matrix** (`02_eval.png`) | Breaks down exact right and wrong predictions at threshold `0.5`. | Diagonal squares = correct predictions; off-diagonal = false positives and missed cancellations. | Shows the exact count of missed cancellations vs. false alarms. |

![EDA Diagnostics](./outputs/01_eda.png)
![Evaluation Diagnostics](./outputs/02_eval.png)
