# 07-Association-Rules: UK E-Commerce Market Basket Mining

Discovers frequent product bundles and cross-sell rules across `30,739` cleaned UK e-commerce invoices (`200` top products) from **Online Retail II**. Compares **Apriori** against **FP-Growth** under identical thresholds (`min_support = 0.02`, `lift >= 1.5`). **Headline result:** Both mine the exact same `228` itemsets and `124` high-lift rules, with `FP-Growth` finishing faster (`5.90s` vs. `6.85s`).

---

## 1. Dataset Card

| Property | Detail |
| :--- | :--- |
| **Source** | Kaggle — [`mashlyn/online-retail-ii-uci`](https://www.kaggle.com/datasets/mashlyn/online-retail-ii-uci) |
| **Scale** | ~1,067,371 transaction lines (2009–2011 UK online retail) |
| **Cleaning** | Removes credit cancellations (`C` prefix), non-positive `Quantity`/`Price`, and non-product fees (`POST`, `DOT`, `M`) |

---

## 2. Theoretical Foundations

### 2.0 Overview
**Association rule mining** is an unsupervised pattern-discovery technique for identifying frequent co-occurrences and conditional relationships ($X \Rightarrow Y$) in transactional databases. Rather than predicting a single target column, it discovers actionable product bundles and cross-sell affinities by filtering itemsets on **Support**, **Confidence**, and **Lift**.

### 2.1 Rule Evaluation Metrics
For an implication $X \Rightarrow Y$ (where $X \cap Y = \emptyset$):
- **Support:** $\text{supp}(X) = P(X)$ — fraction of baskets containing $X$. Filters out rare coincidences.
- **Confidence:** $\text{conf}(X \Rightarrow Y) = P(Y \mid X) = \frac{\text{supp}(X \cup Y)}{\text{supp}(X)}$ — how often $Y$ is bought when $X$ is in the cart. *Limitation:* always high if $Y$ is universally popular.
- **Lift:** $\text{lift}(X \Rightarrow Y) = \frac{\text{supp}(X \cup Y)}{\text{supp}(X)\cdot\text{supp}(Y)}$ — measures true co-occurrence above random chance ($\text{lift} > 1$ = positive association, $1$ = independent).

### 2.2 Apriori Algorithm
- **How it works:** Exploits the **downward-closure property** (any subset of a frequent itemset must be frequent). It generates candidate itemsets level-by-level ($k=1, 2, 3, \dots$) and scans the transaction matrix at each level to prune candidates below `min_support`.
- **Advantages:** Conceptually simple, easy to parallelize level-wise, guaranteed exact itemsets.
- **Disadvantages:** Generates huge numbers of candidate pairs when `min_support` is low or baskets are dense, causing heavy memory and CPU overhead.
- **When to use:** Small catalogs or educational baselines to benchmark against FP-Growth.

### 2.3 FP-Growth (Frequent Pattern Growth)
- **How it works:** Compresses all baskets into a prefix tree (**FP-Tree**) in just two database passes, then recursively mines conditional pattern bases *without* generating explicit candidate pairs.
- **Advantages:** Orders of magnitude faster than Apriori on dense retail data while returning the exact same frequent itemsets.
- **Disadvantages:** The FP-Tree must fit in memory; slightly more complex tree structure to inspect.
- **When to use:** Production market-basket analysis, cross-sell bundling, and large transaction logs.

### 2.4 Practical Extensions (Rule Pruning & Negative Lift)
- **Beyond Lift (Conviction & Leverage):** `leverage` measures $\text{supp}(X \cup Y) - \text{supp}(X)\text{supp}(Y)$ (bounded, additive); `conviction` emphasizes implication directionality ($X \Rightarrow Y$ vs. $Y \Rightarrow X$).
- **Spurious / Negative Association:** Rules with `lift < 1.0` denote substitutes or mutually exclusive purchases, while `lift == 1.0` implies statistical independence.

---

## 3. Pipeline Architecture

```mermaid
flowchart LR
    A["Transaction Logs"] --> B["Invoice Filtering"]
    B --> C["Binary Incidence Matrix"]
    C --> D["Apriori vs. FP-Growth"]
    D --> E["Support, Confidence & Lift"]
```

---

## 4. Inputs & Outputs

| Submodel / Algorithm | Input Type | Features / Data Used | Output Type | What Is Produced |
| :--- | :--- | :--- | :--- | :--- |
| **Apriori** | Boolean `Invoice × Product` incidence matrix | Top 200 UK retail products across cleaned non-cancelled invoices | Frequent itemsets (`min_support=0.02`) | Level-wise frequent itemsets + baseline runtime (seconds) |
| **FP-Growth** | Boolean `Invoice × Product` incidence matrix | Same binary basket matrix compressed into an FP-Tree | Frequent itemsets + `If X -> Then Y` rules | Identical itemsets (faster) + rules filtered by `lift >= 1.5` |

**Key Design Choices:**
- **Lift vs. Confidence Alone:** High-frequency items (e.g., popular bags) inflate Confidence even when items are bought independently; Lift divides by $P(Y)$ to isolate true co-occurrence.
- **Top-200 UK Products & Removing `POST`/`DOT`:** Eliminates shipping fees and long-tail noise so rules reflect genuine product bundling.

---

## 5. Complexity & Model Assumptions

| Algorithm | Time Complexity | Memory / Space | Database Scans | Output Guarantee |
| :--- | :---: | :---: | :---: | :--- |
| **Apriori** | Exponential worst-case $O(2^{|\mathcal{I}|})$ | High (stores candidate lists $C_k$) | $k_{\max}$ scans | **Exact** frequent itemsets |
| **FP-Growth** | Linear-ish in compact FP-Tree size | Medium (prefix tree in RAM) | **2 scans** | **Exact** (identical to Apriori) |

---

## 6. Experimental Results & Diagnostic Visualizations

Executed end-to-end on `online_retail_II.csv` (`30,739` UK invoices × `200` top products, `07-Association-Rules/walkthrough.ipynb`):

| Algorithm | Runtime (s) | Frequent Itemsets (`min_support = 0.02`) | Association Rules (`lift >= 1.5`) |
| :--- | :---: | :---: | :---: |
| **Apriori** | 6.8543 | 228 | 124 |
| **FP-Growth** | **5.9043** | 228 | 124 |

- **Key Takeaway:** `FP-Growth` discovers the exact same `228` frequent itemsets and `124` high-lift rules (`lift >= 1.5`) as `Apriori` in less time (`5.90s` vs. `6.85s`) by avoiding candidate generation.

### Why Did X Happen?
- **Why was `FP-Growth` faster (`5.90s` vs. `6.85s`) on `30,739` invoices, and when would the gap be huge?** Both return identical itemsets, but FP-Growth avoids generating candidate pairs level-by-level. At `min_support = 0.02` on 200 items, the gap is ~14%; lowering `min_support` to `0.005` on thousands of SKUs makes Apriori exponentially slower while FP-Growth stays tractable.

### Diagnostic Visualizations

| Plot / Visual | Why We Used It | How to Interpret It | Key Takeaway |
| :--- | :--- | :--- | :--- |
| **Horizontal Bar Chart** — Top Products (`01_eda.png`) | Inspects the most frequently bought items after cleaning cancellations and fees. | Longer bars = items appearing in more UK invoices. | Popular giftware/cake-stand items dominate, confirming clean product names. |
| **Runtime Bar Chart** (`02_eval.png`) | Compares speed of `Apriori` vs. `FP-Growth` on the exact same baskets. | Shorter bar = faster mining algorithm. | `FP-Growth` (`5.90s`) beats `Apriori` (`6.85s`) by skipping candidate generation. |
| **Scatter Plot** — Support vs. Confidence (`02_eval.png`) | Inspects the quality of all `124` discovered rules at once. | Right = more frequent (`support`), up = more reliable (`confidence`), brighter yellow = stronger `lift`. | Top-right bright dots are the strongest, most frequent product bundles. |

![EDA Diagnostics](./outputs/01_eda.png)
![Evaluation Diagnostics](./outputs/02_eval.png)

---

## 7. Hyperparameter Guide, Limitations & Production Notes

| Knob | What Raising It Does | Effect on Rules |
| :--- | :--- | :--- |
| **`min_support`** | Requires itemsets to appear more often | Faster runtime, fewer rare/niche bundles |
| **`min_threshold` (`lift`)** | Demands stronger co-occurrence above chance | Higher-signal cross-sell rules, fewer total rules |

- **Business Value:** Powers "Frequently Bought Together" carousels, bundle discounts, and warehouse co-location.
- **Limitations & Next Steps:** Restricted to UK top-200 items and ignores purchase **sequence/order**; next steps include country-level segmentation and sequential pattern mining (PrefixSpan).

---

## 8. Interview / Viva Q&A

1. **Why can high `Confidence` alone mislead you?**
   If item $Y$ appears in 80% of all baskets (e.g., a shopping bag), `conf(X -> Y)` will be ~80% even when $X$ and $Y$ are completely independent. `Lift` divides by $P(Y)$ to expose this.
2. **State the downward-closure (anti-monotonicity) property.**
   Any non-empty subset of a frequent itemset must also be frequent—equivalently, no superset of an infrequent itemset can be frequent.
3. **Why did we remove `POST`, `DOT`, `M`, and `C`-prefixed invoices?**
   Those are postage/manual fee lines and cancelled orders—leaving them creates useless rules like `{product} -> {POST}`.

### General Topic Interview Questions

1. **Define Support, Confidence, and Lift.**
   **Support** = $P(A \cup B)$ (frequency); **Confidence** = $P(B \mid A)$ (conditional likelihood); **Lift** = $\frac{P(A \cup B)}{P(A)P(B)}$ (`>1` positive, `=1` independent, `<1` negative/substitute).
2. **What is the Apriori property (downward closure)?**
   All non-empty subsets of a frequent itemset must be frequent—so any superset of an infrequent itemset can be pruned immediately.
3. **What are Apriori's main limitations, and how does FP-Growth solve them?**
   Apriori scans the database repeatedly and generates huge candidate sets. **FP-Growth** compresses transactions into a prefix tree (FP-Tree) in two passes and mines patterns without candidate generation.
4. **What does `Lift < 1` tell you in retail data?**
   The items co-occur *less* often than expected by chance—often indicating substitute products (e.g., two competing brands of tea).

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
      <td rowspan="2"><strong>Data Representations</strong></td>
      <td><strong>Transaction List</strong></td>
      <td>Variable-length list of items per invoice; compact for storage.</td>
    </tr>
    <tr>
      <td><strong>Binary Incidence Matrix</strong> <em>(used)</em></td>
      <td>One-hot <code>Invoice × Product</code> boolean table required by <code>mlxtend</code>.</td>
    </tr>
    <tr>
      <td rowspan="4"><strong>Rule Metrics</strong></td>
      <td><strong>Support</strong></td>
      <td>Fraction of all baskets containing itemset X; filters out rare noise.</td>
    </tr>
    <tr>
      <td><strong>Confidence</strong></td>
      <td>Conditional probability P(Y | X); inflated when Y is universally popular.</td>
    </tr>
    <tr>
      <td><strong>Lift</strong> <em>(primary filter)</em></td>
      <td>Ratio supp(X ∪ Y) / (supp(X)·supp(Y)); &gt; 1 means true co-occurrence.</td>
    </tr>
    <tr>
      <td><strong>Conviction</strong></td>
      <td>Measures implication strength and sensitivity to consequent frequency.</td>
    </tr>
    <tr>
      <td><strong>Pruning Principle</strong></td>
      <td><strong>Downward-Closure</strong></td>
      <td>Any subset of a frequent itemset must be frequent; prunes exponential search.</td>
    </tr>
    <tr>
      <td rowspan="2"><strong>Mining Structures</strong></td>
      <td><strong>Candidate Generation</strong> <em>(Apriori)</em></td>
      <td>Builds level-k pairs iteratively and rescans the matrix at each level.</td>
    </tr>
    <tr>
      <td><strong>FP-Tree</strong> <em>(FP-Growth)</em></td>
      <td>Compresses baskets into a prefix tree in 2 scans, avoiding candidate pairs.</td>
    </tr>
    <tr>
      <td><strong>Rule Metrics</strong></td>
      <td><strong>Leverage</strong></td>
      <td>Difference between observed and expected joint support; 0 means independence.</td>
    </tr>
    <tr>
      <td><strong>Algorithmic Trade-off</strong></td>
      <td><strong>Sequential Patterns</strong></td>
      <td>Tracks ordered purchases over time (unlike unordered market baskets).</td>
    </tr>
  </tbody>
</table>

---

## 10. Setup & Execution

Open [walkthrough.ipynb](./walkthrough.ipynb) in Jupyter or Google Colab and run all cells top-to-bottom.
