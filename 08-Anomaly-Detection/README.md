# 08-Anomaly-Detection: Jet Engine Degradation Monitoring

Detects impending turbofan jet-engine failure (`RUL <= 30` cycles) across **NASA C-MAPSS (`FD001`)** using **strictly healthy-only training** (`RUL > 100`). Compares **Isolation Forest** and **One-Class SVM (RBF)** on active non-constant sensors. **Headline result:** `Isolation Forest` hits `PR-AUC = 0.8969` (`ROC-AUC = 0.9814`) with zero failure labels seen during training.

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

### 2.4 Alternative Anomaly Detectors (GMM Density, LOF, Autoencoders)
- **Gaussian Mixture Anomaly Detection:** Fits a GMM to healthy data and flags points below a chosen log-density threshold (e.g., bottom 1–5% percentile).
- **LOF (Local Outlier Factor):** Compares a point's local density to its neighbors' density—strong when different operating regimes have different densities.
- **Autoencoders (Deep Learning bridge):** Trains a neural bottleneck to reconstruct healthy telemetry and flags high reconstruction error.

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

## 5. Complexity & Model Assumptions

| Detector | Train Time | Inference Time | Space | Key Assumption | Optimum Guarantee |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **Isolation Forest** | $O(t \psi \log \psi)$ | $O(t \log \psi)$ | Low | Anomalies are sparse & easily isolated | Randomized ensemble |
| **One-Class SVM (RBF)** | $O(n^2)$–$O(n^3)$ | $O(n_{\text{sv}} d)$ | $O(n_{\text{sv}} d)$ | Smooth RBF normal manifold | **Global** (convex QP) |

---

## 6. Experimental Results & Diagnostic Visualizations

Executed end-to-end on `train_FD001.txt` (trained strictly on healthy cycles `RUL > 100`, evaluated on units `71–100` against `RUL <= 30`, `08-Anomaly-Detection/walkthrough.ipynb`):

| Detector | PR-AUC | ROC-AUC |
| :--- | :---: | :---: |
| **Isolation Forest** | **0.8969** | **0.9814** |
| **One-Class SVM (RBF)** | 0.8929 | 0.9766 |

- **Key Takeaway:** Without seeing a single failure label during training, `Isolation Forest` achieves `PR-AUC = 0.8969` and `ROC-AUC = 0.9814`, closely followed by `One-Class SVM` (`PR-AUC = 0.8929`, `ROC-AUC = 0.9766`).

### Why Did X Happen?
- **Why did both detectors reach `ROC-AUC ~0.98` without ever seeing failure labels?** Because turbofan wear produces **monotonic multi-sensor drift** (as seen in `s11`), moving degraded cycles steadily away from the healthy early-life cluster.
- **Why did `Isolation Forest` slightly edge out `One-Class SVM` (`PR-AUC 0.8969` vs. `0.8929`)?** Random axis-aligned splits cleanly isolate unidirectional sensor drift while scaling linearly and remaining less sensitive to RBF bandwidth $\gamma$.

### Diagnostic Visualizations

| Plot / Visual | Why We Used It | How to Interpret It | Key Takeaway |
| :--- | :--- | :--- | :--- |
| **Histogram** — Engine Lifetimes (`01_eda.png`) | Shows how many cycles engines typically survive before failing. | X-axis = total cycles; taller bars = most common engine lifespan. | Most engines fail between ~150 and ~250 cycles. |
| **Line Plot** — Sensor Drift (`01_eda.png`) | Checks if sensor readings visibly drift as an engine approaches failure (`RUL -> 0`). | Reading left-to-right (`RUL` shrinking to `0`), an upward/downward curve proves wear is measurable. | Sensor `s11` climbs steadily as engines near failure. |
| **Precision–Recall Curves** (`02_eval.png`) | Compares how accurately `Isolation Forest` and `One-Class SVM` flag `RUL <= 30`. | Curves closer to top-right (`AP` near `1.0`) mean fewer false alarms at high recall. | Both detectors score `AP ~0.89–0.90` without seeing failure labels. |
| **Trajectory Plot** — Engine #71 (`02_eval.png`) | Tracks one unseen engine's anomaly score cycle-by-cycle toward failure. | Score rising above baseline *before* the red dashed `RUL = 30` line = early warning. | Anomaly score climbs sharply ahead of `RUL = 30`. |

![EDA Diagnostics](./outputs/01_eda.png)
![Evaluation Diagnostics](./outputs/02_eval.png)

---

## 7. Hyperparameter Guide, Limitations & Production Notes

| Knob | What Raising It Does | Effect on Alerts |
| :--- | :--- | :--- |
| **`contamination` (iForest)** | Flags a larger % of baseline as outliers | Higher recall, more false maintenance alarms |
| **`nu` (One-Class SVM)** | Allows more healthy points outside the boundary | Tighter envelope, more early alerts |
| **`n_estimators` (iForest)** | Averages more isolation trees | More stable anomaly scores |

- **Business Cost of Errors:** A **False Negative** risks unexpected in-flight engine failure (catastrophic); a **False Positive** causes an unnecessary inspection (moderate cost).
- **Limitations & Next Steps:** `FD001` has a single operating condition; real fleets (`FD002`/`FD004`) require regime-conditioned normalization or rolling-window features.

---

## 8. Interview / Viva Q&A

1. **Why train *only* on `RUL > 100` rather than doing supervised classification?**
   Real industrial maintenance rarely has labeled examples of every future failure mode. Novelty detection flags *any* deviation from healthy operation.
2. **Why do anomalies have shorter path lengths in Isolation Forest?**
   They lie far from dense clusters, so random splits separate them near the root of the tree instead of requiring deep recursive cuts.
3. **What does `nu` mean in One-Class SVM?**
   It is both an upper bound on the fraction of training errors (points outside the envelope) and a lower bound on the fraction of support vectors.
4. **Why drop zero-variance sensors before scaling?**
   Constant sensors carry zero predictive signal and cause degenerate scaling (`std = 0`).

### General Topic Interview Questions

1. **What are the three main types of anomalies in time-series/sensor data?**
   **Point anomalies** (single extreme spike), **Contextual anomalies** (normal value at the wrong time/state, e.g., high power at 3 AM), and **Collective anomalies** (a sequence that is abnormal together).
2. **How can forecasting models (ARIMA / Prophet) be used for anomaly detection?**
   Fit the forecaster on normal history, compute prediction intervals, and flag actual observations whose residuals fall outside the upper/lower bounds.
3. **Why are Isolation Forests fast compared to distance-based detectors?**
   They subsample data and build random split trees without computing an $O(n^2)$ pairwise distance matrix.
4. **What happens if you set `contamination` too high or too low?**
   Too high generates excessive false alarms (low precision); too low misses real early failures (low recall).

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
      <td rowspan="3"><strong>Detection Paradigms</strong></td>
      <td><strong>Supervised Detection</strong></td>
      <td>Trains binary classifier on labeled faults; fails on unseen fault types.</td>
    </tr>
    <tr>
      <td><strong>Unsupervised Detection</strong></td>
      <td>Assumes anomalies are rare in mixed unlabeled data.</td>
    </tr>
    <tr>
      <td><strong>Novelty Detection</strong> <em>(used)</em></td>
      <td>Trains strictly on healthy cycles (<code>RUL > 100</code>) to flag deviations on test engines.</td>
    </tr>
    <tr>
      <td rowspan="2"><strong>Isolation Forest Terms</strong></td>
      <td><strong>Path Length h(x)</strong></td>
      <td>Number of random splits to isolate a point; shorter paths = higher anomaly score.</td>
    </tr>
    <tr>
      <td><strong>Contamination Rate</strong></td>
      <td>Expected fraction of outliers (<code>0.05</code>) used to calibrate decision thresholds.</td>
    </tr>
    <tr>
      <td rowspan="2"><strong>One-Class SVM Terms</strong></td>
      <td><strong>Support Vectors</strong></td>
      <td>Boundary points defining the normal-operation envelope in RBF kernel space.</td>
    </tr>
    <tr>
      <td><strong>ν Parameter</strong></td>
      <td>Upper bound on training outliers and lower bound on support-vector fraction.</td>
    </tr>
    <tr>
      <td rowspan="2"><strong>Prognostics Terms</strong></td>
      <td><strong>Remaining Useful Life (RUL)</strong></td>
      <td>Cycles remaining before failure (<code>max_cycle - cycle</code>); degraded defined as <code>RUL <= 30</code>.</td>
    </tr>
    <tr>
      <td><strong>Zero-Variance Filtering</strong></td>
      <td>Drops constant sensors that add no signal and distort scaling.</td>
    </tr>
    <tr>
      <td><strong>Other Detectors</strong></td>
      <td><strong>GMM Density / LOF</strong></td>
      <td>Flags lowest-likelihood Gaussian points (GMM) or low local-density points (LOF).</td>
    </tr>
    <tr>
      <td><strong>Deep Learning Bridge</strong></td>
      <td><strong>Autoencoder Anomaly</strong></td>
      <td>Flags samples with high reconstruction error after training on healthy data.</td>
    </tr>
  </tbody>
</table>

---

## 10. Setup & Execution

Open [walkthrough.ipynb](./walkthrough.ipynb) in Jupyter or Google Colab and run all cells top-to-bottom.
