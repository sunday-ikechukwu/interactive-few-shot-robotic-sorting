# Interactive Few-Shot Concept Grounding for Continual Robotic Sorting

[![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=)](https://python.org)
[![DINOv2](https://img.shields.io/badge/Vision%20Backbone-DINOv2-blueviolet)](https://github.com/facebookresearch/dinov2) 
[![Model](https://img.shields.io/badge/Model-dinov2_vits14-1877F2)](https://github.com/facebookresearch/dinov2)
[![OpenCV](https://img.shields.io/badge/Computer%20Vision-OpenCV-5C3EE8?logo=opencv&logoColor=red)](https://opencv.org) 
[![Pybullet](https://img.shields.io/badge/Physics%20Engine-Pybullet-orange)](https://pybullet.org)
[![Inference](https://img.shields.io/badge/Inference-CPU-success)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An interactive human-in-the-loop robotic sorting system built for resource-constrained edge hardware (CPU-only). The system pairs frozen **DINOv2-small** visual embeddings with an **episodic centroid memory** and an **offline Windows SAPI5 voice interface** to learn novel objects from few-shot webcam demonstrations, resolve perceptual ambiguity through dialogue, and execute closed-loop pick-and-place in a **PyBullet** 3D tabletop environment.

> **Project Website & Demo Video:** `[Add your GitHub Pages URL here once live]`

## Repository Structure

```bash
├── src/
│   ├── perception.py          # OpenCV webcam stream, HUD state overlay, 280x280 Target ROI crop
│   ├── feature_extractor.py   # Frozen DINOv2-small (dinov2_vits14) CPU feature extraction + L2 norm
│   ├── continual_memory.py    # Episodic centroid memory, cosine similarity, dual-threshold + margin policy
│   ├── hri_interface.py       # Asynchronous offline Windows SAPI5 voice dialogue (pyttsx3)
│   └── simulation.py          # PyBullet 7-DOF Franka Panda tabletop station + waypoint IK
├── evaluation/                # Saved live benchmark logs, markdown reports, and 3-panel plot
├── main.py                    # Master closed-loop application (Webcam + HRI + PyBullet)
├── test_memory_pipeline.py    # Phase 1 standalone loop (Perception + Memory + Voice, without PyBullet)
├── live_benchmark.py          # Interactive webcam script to record real tilt/latency benchmarks
├── evaluate.py                # Generates evaluation/benchmark_metrics.png and EVALUATION_REPORT.md
└── requirements.txt           # Python dependencies
```
---

## Requirements & Setup

Tested on **Windows** (DirectShow webcam capture, native OpenGL for PyBullet, SAPI5 speech synthesis) on an **Intel Core i5-6200U (CPU-only, 8 GB RAM)**.

1. **Create and activate a virtual environment:**
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

2. **Install dependencies (PyTorch CPU build recommended if you have no NVIDIA GPU):**
   ```powershell
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
   pip install -r requirements.txt
   pip install matplotlib
   ```
   *(First run downloads and caches `dinov2_vits14` (~85 MB) via `torch.hub`.)*

---

## Usage

### 1. Run the Full Closed-Loop System
```powershell
python main.py
```
This opens the **Robot Perception HUD** (webcam) and the **PyBullet 3D Station** side by side:
* **`SPACE`** — Crop the centered Target ROI box, extract DINOv2 features, and evaluate memory (`NOVEL`, `AMBIGUOUS`, or `CONFIDENT`).
* **`C`** — Clear saved episodic memory (`data/memory.pkl`).
* **`Q` / `ESC`** — Save memory and shut down cleanly.

### 2. Run Individual Module Checks
Each module includes a self-contained test mode:
```powershell
python src/perception.py          # Verify webcam stream, HUD colors, and ROI crop
python src/feature_extractor.py   # Verify DINOv2 CPU inference latency and cosine similarity
python src/continual_memory.py    # Unit-test centroid updates and threshold logic
python src/hri_interface.py       # Verify offline Windows SAPI5 voice protocols
python src/simulation.py          # Test 6-phase PyBullet pick-and-place across Bins 1-3
python test_memory_pipeline.py    # Test Phase 1 loop without launching PyBullet
```

### 3. Reproduce Benchmarks & Figures
```powershell
python live_benchmark.py          # Collect live webcam tilt & latency measurements into evaluation/
python evaluate.py                # Render evaluation/benchmark_metrics.png and EVALUATION_REPORT.md
```

## Acknowledgements
* Episodic centroid memory design inspired by **Centroid-Based Concept Learning (CBCL)** (Ayub et al.).
* Visual feature backbone powered by **Meta AI DINOv2** (`dinov2_vits14`).

