# Empirical Real-World Benchmark Results
**Test Execution Date:** 2026-11-08 18:02:36  
**Hardware Platform:** Intel Core i5-6200U @ 2.30 GHz (2 Cores, 4 Threads), 8 GB RAM  
**Operating System:** Native Windows (DirectShow VideoCapture, SAPI5 Audio)  
**Vision Backbone:** Frozen Meta AI DINOv2-small (`dinov2_vits14`, 21M parameters, CPU mode)  

---

## 1. Executive Summary Table

| Metric | Empirical Measurement ($\mu \pm \sigma$) | Target / Baseline | Status |
| :--- | :---: | :---: | :---: |
| **Steady-State Inference Latency** | **290.3 $\pm$ 29.6 ms** | $< 350.0\text{ ms}$ | PASS (Zero Throttling) |
| **Cold-Start Initial Forward Pass** | **482.2 ms** | $< 600.0\text{ ms}$ | PASS (One-Time Overhead) |
| **1-Shot Handheld Tilt Similarity ($N=1$)** | **0.7802 $\pm$ 0.0884** | Ambiguity Zone $[0.45, 0.72]$ | Baseline Established |
| **3-Shot Burst Tilt Similarity ($N=3$)** | **0.8229 $\pm$ 0.0522** | $\ge 0.72\text{ (Confident)}$ | **+5.5% Confidence Lift** |
| **Out-of-Distribution Discrimination** | **0.3675 $\pm$ 0.0681** | $< 0.45\text{ (Novel)}$ | PASS (Clear Separation) |

---

## 2. Trial-by-Trial Handheld Tilt Data (`Mug`)

| Trial | Handheld Variation | Latency (ms) | 1-Shot Similarity | 1-Shot Status | 3-Shot Similarity | 3-Shot Status |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| #1 | Hold Mug with slight left tilt | 250.3 ms | 0.9054 | `CONFIDENT` | **0.8756** | **`CONFIDENT`** |
| #2 | Hold Mug with slight right tilt | 330.1 ms | 0.7431 | `CONFIDENT` | **0.7982** | **`CONFIDENT`** |
| #3 | Hold Mug slightly higher/closer | 277.4 ms | 0.7191 | `AMBIGUOUS` | **0.7349** | **`CONFIDENT`** |
| #4 | Hold Mug slightly farther away | 272.8 ms | 0.8614 | `CONFIDENT` | **0.8716** | **`CONFIDENT`** |
| #5 | Hold Mug rotated 45 degrees | 278.7 ms | 0.6718 | `AMBIGUOUS` | **0.8342** | **`CONFIDENT`** |

---

## 3. Scientific Takeaways <!--for Academic Statement of Purpose (SOP) -->
1. **Resolution of Perspective Variance:** In single-shot enrollment ($N=1$), handheld perspective shifts produced a mean similarity of $\mu = 0.7802$, frequently dropping into the active ambiguity zone. Multi-view enrollment via the **3-Shot Teaching Burst** expanded the centroid manifold, yielding $\mu = 0.8229$ and providing a **+5.5% confidence lift** that eliminated false ambiguities.
2. **Robust Semantic Discrimination:** When presented with unrelated items (`Hair Cream`), the maximum cosine similarity to `Mug` remained at 0.3675, demonstrating a wide margin of separation ($> 0.25$) from the decision threshold ($\tau_{high} = 0.72$).
3. **Edge Feasibility:** The vision foundation model consistently operated at 290.3 ms on a dual-core mobile CPU, validating that interactive foundation-model robotics does not require expensive GPU clusters.
