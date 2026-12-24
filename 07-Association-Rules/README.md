# 07-Association-Rules: UK E-Commerce Market Basket Mining

End-to-end frequent itemset mining and association rule discovery comparing **Apriori** and **FP-Growth** on **Online Retail II (UCI)** (`~1M` UK e-commerce invoice lines).

---

## 1. Dataset Card

| Property | Detail |
| :--- | :--- |
| **Source** | Kaggle â€” [`mashlyn/online-retail-ii-uci`](https://www.kaggle.com/datasets/mashlyn/online-retail-ii-uci) |
| **Scale** | ~1,067,371 transaction lines (2009â€“2011 UK online retail) |
| **Cleaning** | Removes credit cancellations (`C` prefix), non-positive `Quantity`/`Price`, and non-product fees (`POST`, `DOT`, `M`) |

---

## 2. Theoretical Foundations

For itemsets $X, Y \subseteq \mathcal{I}$ with $X \cap Y = \emptyset$:
- **Support:** $\text{supp}(X) = \frac{|\{T \in \mathcal{D} : X \subseteq T\}|}{|\mathcal{D}|}$ (frequency of co-occurrence).
- **Confidence:** $\text{conf}(X \Rightarrow Y) = P(Y \mid X) = \frac{\text{supp}(X \cup Y)}{\text{supp}(X)}$. High confidence can be misleading if $Y$ itself is very frequent.
- **Lift:** $\text{lift}(X \Rightarrow Y) = \frac{\text{supp}(X \cup Y)}{\text{supp}(X)\cdot\text{supp}(Y)}$. $\text{lift} > 1$ confirms positive dependence beyond independent chance.
- **Apriori vs. FP-Growth:**
  - **Apriori** relies on the *downward-closure (anti-monotonicity)* property: any subset of a frequent itemset must also be frequent. It performs breadth-first candidate generation and multiple database scans.
  - **FP-Growth** compresses transactions into a prefix tree (**FP-Tree**) in two scans and mines conditional pattern bases recursively *without* explicit candidate generation, yielding major speedups on dense baskets.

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
