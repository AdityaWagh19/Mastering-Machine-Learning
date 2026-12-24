# 08-Anomaly-Detection: Jet Engine Degradation Monitoring

End-to-end unsupervised anomaly detection comparing **Isolation Forest** and **One-Class SVM** on **NASA C-MAPSS Turbofan Jet Engine** telemetry (`FD001`).

---

## 1. Dataset Card

| Property | Detail |
| :--- | :--- |
| **Source** | Kaggle — [`behrad3d/nasa-cmaps`](https://www.kaggle.com/datasets/behrad3d/nasa-cmaps) |
| **Subset** | `train_FD001.txt` (100 engines run-to-failure, 21 sensors + 3 operational settings) |
| **Protocol** | Unsupervised training strictly on healthy early-life cycles (`RUL > 100`, units 1–70); evaluated on full trajectories of units 71–100 against `RUL <= 30` |

---

## 2. Theoretical Foundations

In predictive maintenance, failures are rare, costly, and diverse—meaning we often cannot collect labeled examples of every possible fault. Instead, **unsupervised / novelty detection** learns what *healthy operation* looks like and flags deviations as anomalies.

### 2.1 Remaining Useful Life (RUL) & Healthy Baseline Protocol
Each engine runs from healthy state (`cycle = 1`) until failure (`max_cycle`). We define $\text{RUL} = \text{max\_cycle} - \text{cycle}$. By training detectors *only* on early-life cycles (`RUL > 100`) of engines 1–70, the models never see failure labels—they must detect emerging degradation on unseen engines 71–100 purely from sensor drift.

### 2.2 Isolation Forest
Most algorithms try to profile normal points first. **Isolation Forest** flips the idea: anomalies are "few and different," so they are much easier to isolate. It builds random binary trees by picking a random sensor and a random split value. Normal points sit in dense clusters and require many splits to isolate, whereas degraded readings sit far from the cluster and are isolated near the root (short path length $E[h(x)]$). The anomaly score is:
$$s(x, n) = 2^{-\frac{E[h(x)]}{c(n)}}$$
Values close to $1$ indicate strong anomalies; values below $0.5$ indicate normal behavior.

### 2.3 One-Class SVM
**One-Class SVM** maps healthy telemetry into an RBF kernel space and learns the tightest boundary enclosing the normal data. The hyperparameter $\nu \in (0, 1]$ acts as an upper bound on the fraction of training points allowed outside the boundary (outliers). Any future cycle falling outside that learned envelope receives a negative decision score.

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
