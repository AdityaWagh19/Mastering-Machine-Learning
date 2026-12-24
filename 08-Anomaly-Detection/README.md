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

### 2.0 Overview
**Anomaly detection** identifies rare observations that deviate significantly from normal system behavior. Because real-world failures are scarce and diverse, **unsupervised / novelty detection** trains exclusively on healthy operational data to model the normal manifold and assigns continuous anomaly scores to new observations without requiring labeled fault examples during training.

### 2.1 Novelty Detection Protocol (Healthy-Only Training)
- **How it works:** Detectors are trained *only* on early-life cycles (`RUL > 100`) where engines operate normally, then scored on unseen engines across their entire life toward failure (`RUL <= 30`).
- **Advantages:** Requires zero failure labels during training and generalizes to previously unseen fault modes.
- **Disadvantages:** Assumes the healthy training window covers all normal operating regimes (e.g., all altitudes/throttles); otherwise normal regime shifts trigger false alarms.

### 2.2 Isolation Forest
- **How it works:** Builds random binary trees by choosing a random sensor and split threshold. Outliers sit away from dense healthy clusters and are isolated near the root in fewer splits $E[h(x)]$, producing higher anomaly scores:
  $$s(x, n) = 2^{-\frac{E[h(x)]}{c(n)}}$$
- **Advantages:** Linear time complexity $O(n \log n)$, handles high-dimensional sensor telemetry well, no distance matrix required, minimal tuning (`contamination`, `n_estimators`).
- **Disadvantages:** Axis-aligned splits can struggle with diagonal/correlated anomalies; less effective if anomalies form a dense cluster of their own.
- **When to use:** Default choice for high-dimensional tabular or industrial sensor anomaly detection.

### 2.3 One-Class SVM (RBF Kernel)
- **How it works:** Maps healthy observations into an RBF kernel space and learns the tightest boundary enclosing normal data, allowing at most a fraction $\nu \in (0, 1]$ of training points outside the boundary.
- **Advantages:** Learns smooth, curved, non-axis-aligned envelopes around complex multi-sensor correlations.
- **Disadvantages:** Sensitive to `nu` and `gamma` hyperparameters; scales poorly ($O(n^2)$–$O(n^3)$) on large datasets; requires strict feature scaling.
- **When to use:** Small-to-medium, tightly correlated continuous telemetry where curved normal envelopes matter.

---

## 3. Pipeline Architecture

```mermaid
flowchart LR
    A["Sensor Telemetry"] --> B["Healthy Baseline Split"]
    B --> C["Standardization"]
    C --> D["Unsupervised Detectors"]
    D --> E["PR-AUC & Degradation Trajectory"]
```

---

## 4. Inputs & Outputs

| Submodel / Detector | Input Type | Features / Data Used | Output Type | What Is Produced |
| :--- | :--- | :--- | :--- | :--- |
| **Isolation Forest** | Standardized active sensor telemetry (trained on `RUL > 100` only) | Non-constant turbofan sensors (`s2..s21`) across healthy cycles | Continuous anomaly score (path-length) | Early degradation warning score + PR-AUC / ROC-AUC vs `RUL <= 30` |
| **One-Class SVM (RBF)** | Standardized active sensor telemetry (trained on `RUL > 100` only) | Same healthy baseline sensors mapped into RBF kernel space | Continuous anomaly score (margin distance) | Nonlinear normal-envelope score + PR-AUC / ROC-AUC vs `RUL <= 30` |

**Key Design Choices:**
- **Healthy-Only Training (`RUL > 100`) vs. Supervised Classification:** Simulates real predictive maintenance where failure labels are unavailable at training time; detectors learn healthy operation only.
- **Dropping Zero-Variance Sensors:** Constant sensors carry zero information and cause division-by-zero or redundant splits.

---

## 5. Setup & Execution

Open [walkthrough.ipynb](./walkthrough.ipynb) in Jupyter or Google Colab and run all cells top-to-bottom.
---

## 6. Key Terms & Concepts

| Concept | What It Is & Why It's Used | Common Types / Choice Used Here |
| :--- | :--- | :--- |
| **Detection Paradigms** | Defines what label information is available when learning normal vs. faulty behavior. | **Supervised** (needs fault labels), **Unsupervised** (mixed unlabeled data), **Semi-Supervised / Novelty** (trained on healthy data only—*used here*). |
| **Tree Isolation Concepts** | Quantifies how easily a point is separated from the bulk of normal data by random splits. | **Path Length $h(x)$** (shorter = more anomalous), **Contamination Rate** (expected outlier fraction—set to `0.05`). |
| **Margin & Support Vectors ($\nu$)** | Defines a boundary enclosing normal observations in kernel space. | **Support Vectors** (boundary points), **$\nu$ Parameter** (upper bound on training outliers & lower bound on support vectors in One-Class SVM). |
| **Prognostics & Signal Cleaning** | Domain-specific concepts for tracking equipment wear over time. | **Remaining Useful Life (RUL)** (cycles remaining before failure), **Zero-Variance Filtering** (drops constant sensors). |
