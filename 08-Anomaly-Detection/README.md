# 08-Anomaly-Detection: Jet Engine Degradation Monitoring

End-to-end unsupervised anomaly detection comparing **Isolation Forest** and **One-Class SVM** on **NASA C-MAPSS Turbofan Jet Engine** telemetry (`FD001`).

---

## 1. Dataset Card

| Property | Detail |
| :--- | :--- |
| **Source** | Kaggle â€” [`behrad3d/nasa-cmaps`](https://www.kaggle.com/datasets/behrad3d/nasa-cmaps) |
| **Subset** | `train_FD001.txt` (100 engines run-to-failure, 21 sensors + 3 operational settings) |
| **Protocol** | Unsupervised training strictly on healthy early-life cycles (`RUL > 100`, units 1â€“70); evaluated on full trajectories of units 71â€“100 against `RUL <= 30` |

---

## 2. Theoretical Foundations

- **Novelty / Semi-Supervised Anomaly Detection:** Detectors are trained *exclusively* on normal operational telemetry so they learn the healthy manifold without ever seeing failure labels.
- **Isolation Forest:** Exploits the observation that anomalies are "few and different." By recursively partitioning data with random axis-aligned splits, anomalous points are isolated closer to the root of each tree, yielding shorter average path lengths $E[h(x)]$:
  $$s(x, n) = 2^{-\frac{E[h(x)]}{c(n)}}$$
  where $c(n)$ is the average path length of an unsuccessful BST search. Scores $s \to 1$ indicate anomalies.
- **One-Class SVM:** Maps healthy data into a high-dimensional RBF kernel space and finds a hyperplane separating the data from the origin with maximum margin, parameterized by $\nu \in (0, 1]$ (an upper bound on training outliers and lower bound on support vectors).

---

## 3. Pipeline Architecture

```mermaid
flowchart LR
    A["train_FD001.txt"] --> B["Compute Remaining Useful Life (RUL)"]
    B --> C["Fit StandardScaler on Healthy Cycles (RUL > 100)"]
    C --> D1["Isolation Forest"]
    C --> D2["One-Class SVM (RBF)"]
    D1 --> E["PR-AUC & ROC-AUC vs RUL <= 30 + Engine Trajectory Plot"]
    D2 --> E
```

---

## 4. Setup & Execution

Open [walkthrough.ipynb](./walkthrough.ipynb) in Jupyter or Google Colab and run all cells top-to-bottom.
