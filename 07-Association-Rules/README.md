# 07-Association-Rules: UK E-Commerce Market Basket Mining

End-to-end frequent itemset mining and association rule discovery comparing **Apriori** and **FP-Growth** on **Online Retail II (UCI)** (`~1M` UK e-commerce invoice lines).

---

## 1. Dataset Card

| Property | Detail |
| :--- | :--- |
| **Source** | Kaggle — [`mashlyn/online-retail-ii-uci`](https://www.kaggle.com/datasets/mashlyn/online-retail-ii-uci) |
| **Scale** | ~1,067,371 transaction lines (2009–2011 UK online retail) |
| **Cleaning** | Removes credit cancellations (`C` prefix), non-positive `Quantity`/`Price`, and non-product fees (`POST`, `DOT`, `M`) |

---

## 2. Theoretical Foundations

Association rule mining discovers co-occurrence patterns of the form $X \Rightarrow Y$ ("customers who buy $X$ also tend to buy $Y$").

### 2.1 Core Rule Metrics: Support, Confidence, and Lift
- **Support:** How often an itemset appears across all baskets:
  $$\text{supp}(X) = \frac{\text{baskets containing } X}{\text{total baskets}}$$
  Low-support rules may just be coincidences.
- **Confidence:** The conditional probability of buying $Y$ given $X$ was bought:
  $$\text{conf}(X \Rightarrow Y) = \frac{\text{supp}(X \cup Y)}{\text{supp}(X)}$$
  *Trap:* If $Y$ is a bestseller bought by almost everyone (e.g., a shopping bag), confidence will be high even if $X$ and $Y$ are unrelated.
- **Lift:** Corrects confidence by dividing by $Y$'s baseline popularity:
  $$\text{lift}(X \Rightarrow Y) = \frac{\text{supp}(X \cup Y)}{\text{supp}(X) \cdot \text{supp}(Y)}$$
  $\text{lift} = 1$ means independence; $\text{lift} > 1$ indicates genuine positive co-occurrence.

### 2.2 Apriori vs. FP-Growth
Testing every possible combination of 200 products ($2^{200}$) is computationally impossible. Both algorithms prune the search space using the **downward-closure principle**: *if an itemset is rare, any larger itemset containing it must also be rare.*
- **Apriori** works level-by-level (1-itemsets $\to$ 2-itemsets $\to$ 3-itemsets), generating candidate pairs and scanning the basket matrix repeatedly.
- **FP-Growth** avoids candidate generation altogether: it compresses all baskets into a compact prefix tree (**FP-Tree**) in two passes and mines frequent patterns recursively, making it dramatically faster on dense retail data.

---

## 3. Pipeline Architecture

```mermaid
flowchart LR
    A["online_retail_II.csv"] --> B["Clean Cancellations, Negatives & Postage"]
    B --> C["Pivot Invoice x Product Boolean Matrix"]
    C --> D1["Apriori (Timing + Itemsets)"]
    C --> D2["FP-Growth (Timing + Itemsets)"]
    D1 --> E["Association Rules (Lift >= 1.5, Support vs Confidence)"]
    D2 --> E
```

---

## 4. Setup & Execution

Open [walkthrough.ipynb](./walkthrough.ipynb) in Jupyter or Google Colab and run all cells top-to-bottom.
