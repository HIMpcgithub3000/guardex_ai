# 🏭 Guardex AI: Industrial Conveyor Analytics & Zero-Shot Classical Vision

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLO26--seg%20%7C%20ByteTrack-00FFFF?style=for-the-badge)](https://docs.ultralytics.com/)
[![OpenCV](https://img.shields.io/badge/OpenCV-Classical%20CV%20%7C%20Optical%20Flow-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![Dataset](https://img.shields.io/badge/Benchmark-SteelDS%20(Zenodo%2020271102)-FFD21E?style=for-the-badge)](https://zenodo.org/records/20271102)

An end-to-end **Industrial Computer Vision** suite addressing two real-world factory vision problems: (**Task 1**) real-time conveyor belt object counting, per-item speed estimation, and bare-belt speed tracking on **SteelDS** using **YOLO26-seg + ByteTrack + bare-belt Lucas-Kanade Optical Flow** (alongside an illumination-robust OpenCV baseline); and (**Task 2**) cold-start product detection on unseen objects with **zero labelled data and zero pre-trained neural detectors**, implemented purely with classical **OpenCV + NumPy** at edge-CPU speed (~28 ms/image).

---

## 📑 Table of Contents
1. [Problem Statements & Motivation](#1-problem-statements--motivation)
2. [System Architectures & Pipelines](#2-system-architectures--pipelines)
3. [Datasets & Test Scenarios](#3-datasets--test-scenarios)
4. [Benchmark Results & Visual Proof](#4-benchmark-results--visual-proof)
5. [Core Vision Engineering Details](#5-core-vision-engineering-details)
6. [Repository Structure](#6-repository-structure)
7. [Quickstart & Usage](#7-quickstart--usage)
8. [References](#8-references)

---

## 1. Problem Statements & Motivation

### Task 1 — Live Conveyor Belt Analytics (`SteelDS`)
A factory overhead CCTV camera monitors a moving conveyor belt, and plant operations require three live telemetry numbers:
1. **Objects Passed:** Cumulative count crossing a virtual counting line without double-counting when items jitter or stop.
2. **Speed of Each Object ($\text{m/s}$):** Calibrated per-track velocity smoothed over a sliding window (`8` frames).
3. **Speed of the Belt Itself ($\text{m/s}$):** Independent belt surface velocity capable of distinguishing `MOVING`, `SLOW`, and `STOPPED` states even during empty gaps.

### Task 2 — Unseen Product Detection Without Training (`Zero-Shot Classical CV`)
When a brand-new product arrives on the line with **no labelled dataset and no time to train**, the system must locate and label every instance on an edge device—under the strict constraint of **no YOLO and no pre-trained detectors of any kind** (no SSD, Faster R-CNN, DETR, SAM, Grounding DINO, OWL-ViT, or VLMs).

### Key Industrial Challenges
* **Touching & Clustered Items:** Overhead scrap/parts and packed produce touch on the belt, causing naive connected components to merge multiple instances into one blob.
* **Belt Stoppages & Empty Gaps:** If belt speed were averaged from tracked objects, an empty belt would falsely report zero motion, and a belt stoppage could double-count an item sitting on the counting line.
* **Illumination Drift & Soft Shadows:** Overhead factory lighting flickers and casts soft contact shadows that must be decoupled from true object foregrounds.
* **Edge Deployment Under Zero-Label Constraints:** Task 2 must run cleanly on CPU in milliseconds using only interpretable color, texture, and geometric features.

---

## 2. System Architectures & Pipelines

### Task 1: Dual-Mode Conveyor Telemetry Pipeline
```mermaid
flowchart LR
  IN["Overhead CCTV Frame"] --> CAL["Yellow Rail Calibration (1.0 m -> mpp)"]
  CAL --> DET{"Detection Backend"}
  DET -- "Learned Mode" --> Y26["YOLO26n-seg (Steel / Copper) + ByteTrack"]
  DET -- "Classical Fallback" --> BG["LAB-Normalized BgSub + Distance Split + Hungarian"]
  CAL --> OPT["Bare-Belt Mask (dilated ~fg) + Shi-Tomasi + LK Optical Flow"]
  Y26 --> TELEM["Line Crossing Counter + 8-Frame Velocity (m/s)"]
  BG --> TELEM
  OPT --> STAT["Belt Speed (m/s) & State (MOVING / SLOW / STOPPED)"]
  TELEM --> HUD["Live Annotated Video & Telemetry"]
  STAT --> HUD
```

### Task 2: Pure Classical CV Search, Describe & Match Pipeline
```mermaid
flowchart LR
  IMG["Input Photo (max_side=800)"] --> LAB["Border-Median CIE LAB Chroma Saliency + Otsu"]
  LAB --> HOLE["Hole Fill + Saddle-Verified Peaks"]
  HOLE --> VOR["Radical Voronoi Split (d^2 - r^2)"]
  VOR --> DESC["Region Descriptor: HSV Hue + LAB (a,b) + 8-Neighbor LBP + Circularity"]
  DESC --> MODE{"Reference Mode"}
  MODE -- "Zero Labels" --> K2["Farthest-Pair 2-Means Prototype Discovery"]
  MODE -- "1-Shot (--ref crop)" --> REF["Single-Crop Template Descriptor"]
  K2 --> MATCH["Bhattacharyya + Cosine Score in [0, 1]"]
  REF --> MATCH
  MATCH --> OUT["Labeled Boxes, Confidence & Counts (~28 ms CPU)"]
```

| Pipeline Component | Task 1 Classical Baseline | Task 1 Trained Model | Task 2 Classical Detector |
| :--- | :--- | :--- | :--- |
| **Algorithm Family** | Illumination-Norm BgSub + Distance Split | **YOLO26n-seg** (`yolo26n-seg.pt`) + ByteTrack | LAB Chroma Saliency + Radical Voronoi + LBP |
| **Pre-trained Weights** | None (Pure OpenCV / SciPy) | Kaggle 20-epoch fine-tuned weights (`6.58 MB`) | **Strictly None** (Pure OpenCV + NumPy) |
| **Outputs** | Counts, Object Speed, Belt Speed | Instance Masks, Counts, Speeds (belt + item) | Bounding Boxes, Class Labels, Match Scores |
| **Hardware Target** | Local CPU (macOS / Edge) | Kaggle GPU / Apple Silicon MPS (`best.pt`) | Edge CPU (**~28.4 ms** / image) |

---

## 3. Datasets & Test Scenarios

### Task 1 Benchmark: SteelDS ([Zenodo 20271102](https://zenodo.org/records/20271102))
* **Domain:** Real overhead factory conveyor footage across industrial splits `a1`–`a5` (including empty gaps, touching metal clusters, glare, and variable feed density).
* **Calibration:** Automatic yellow side-rail detection in HSV space maps inner belt pixel width directly to the `1.0 m` physical conveyor span (`meters_per_pixel`).
* **Supervised Segmentation Labels (`a1`):** [`kaggle_artifacts/steelds_yolo26.yaml`](kaggle_artifacts/steelds_yolo26.yaml) configures two industrial material classes:
  * `0`: **`steel`**
  * `1`: **`copper`**

### Task 2 Benchmark Scene ([`task2_classical_detector/input_apples_oranges.jpg`](task2_classical_detector/input_apples_oranges.jpg))
* **Scenario:** Top-down industrial surface containing **5 red apples** and **4 oranges** (`9` instances total), including **near-touching pairs** and **soft ambient contact shadows** to stress-test segmentation and splitting without neural networks.

---

## 4. Benchmark Results & Visual Proof

### Task 1: YOLO26n-seg Training Results (`SteelDS` `a1`, 20 Epochs on Kaggle GPU)
Trained with `imgsz=640`, `batch=16`, `lr0=0.01`, `close_mosaic=10`, `amp=true`, `cls_remap=true` ([`args.yaml`](kaggle_artifacts/runs_yolo26/steelds_yolo26n_seg/args.yaml)). Full epoch history is stored in [`results.csv`](kaggle_artifacts/runs_yolo26/steelds_yolo26n_seg/results.csv).

| Metric | Bounding Box (`(B)`) | Instance Mask (`(M)`) |
| :--- | :---: | :---: |
| **Precision** | `92.69%` | `92.78%` |
| **Recall** | `91.97%` | `92.04%` |
| **mAP@0.50** | **`96.42%`** | **`96.14%`** |
| **mAP@0.50:0.95** | **`92.61%`** | **`86.02%`** |
| **Model Artifact** | [`weights/best.pt`](weights/best.pt) (`6.58 MB`) | [`weights/best.pt`](weights/best.pt) (`6.58 MB`) |

<p align="center">
  <img src="kaggle_artifacts/runs_yolo26/steelds_yolo26n_seg/results.png" alt="YOLO26n-seg Training Metrics" width="48%"/>
  <img src="kaggle_artifacts/runs_yolo26/steelds_yolo26n_seg/confusion_matrix_normalized.png" alt="Normalized Confusion Matrix" width="48%"/>
</p>
<p align="center">
  <img src="kaggle_artifacts/runs_yolo26/steelds_yolo26n_seg/BoxPR_curve.png" alt="Box Precision-Recall Curve" width="48%"/>
  <img src="kaggle_artifacts/runs_yolo26/steelds_yolo26n_seg/MaskPR_curve.png" alt="Mask Precision-Recall Curve" width="48%"/>
</p>

### Task 2: Classical CV Detector Results (CPU, Zero Pre-trained Models)
Verified inside the executed notebook [`task2_classical_detector.ipynb`](task2_classical_detector/task2_classical_detector.ipynb) and standalone script [`task2_classical_detector.py`](task2_classical_detector/task2_classical_detector.py):

| Mode | Configuration | Detected Counts | Match Scores | Circularity Range | CPU Latency |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Zero-Label Discovery** | Farthest-pair 2-means prototypes (`thresh=0.58`) | **`Apple: 5, Orange: 4`** (`9/9`) | `0.987 – 0.999` | `0.792 – 0.900` | **`28.4 ms`** |
| **1-Shot Single SKU** | Single crop `NewSKU_Apple` (`thresh=0.72`) | **`NewSKU_Apple: 5`** (`5/5`, 0 FP) | `0.981 – 0.999` | `0.792 – 0.891` | **`13.8 ms`** |
| **1-Shot Two SKUs** | One crop per class (`Apple`, `Orange`, `thresh=0.58`) | **`Apple: 5, Orange: 4`** (`9/9`) | `>= 0.58` | `0.792 – 0.900` | **`13.0 ms`** |

<p align="center">
  <img src="task2_classical_detector/input_apples_oranges.jpg" alt="Task 2 Input Image" width="48%"/>
  <img src="task2_classical_detector/output_apples_oranges_detected.jpg" alt="Task 2 Detected Output" width="48%"/>
</p>

---

## 5. Core Vision Engineering Details

### Task 1 Highlights (`steelds_kaggle_notebook.ipynb` & `guardex_local_runner.ipynb`)
1. **Resumable HTTP Range Streaming:** Streams individual `.mp4` clips and `a1` polygon label subsets directly from Zenodo multi-GB archives without downloading unnecessary multi-GB ZIPs (`download_steelds`, `prepare_steelds_yolo_dataset`).
2. **Illumination-Robust OpenCV Fallback (`detect_objects`):** Normalizes frame luminance ratio against a median belt reference plus CIE LAB chroma (`a, b`) deviations, preventing lighting drops or glare shifts from breaking segmentation.
3. **Bare-Belt Lucas-Kanade Optical Flow (`estimate_belt_speed`):** Dilates the foreground mask by $15 \times 15$ and tracks `cv2.goodFeaturesToTrack` corners **strictly outside objects** via `cv2.calcOpticalFlowPyrLK`, computing median vertical displacement calibrated by `meters_per_pixel * effective_fps`.
4. **Line-Crossing Hysteresis (`ConveyorTracker`):** Tracks centroids via Hungarian assignment (`linear_sum_assignment`), smooths speed over an 8-frame displacement deque, and deduplicates crossings by track ID so vibrating or stopped items never double-count.

### Task 2 Highlights (`task2_classical_detector.py`)
1. **Shadow-Suppressing Proposal Search (`propose_regions`):** Estimates background LAB median from 12 px borders and weights chromatic shift ($\Delta_{ab} + 0.35\,\Delta_L$) with Otsu thresholding and hole-filling (eliminating false splits on apple stems/glints).
2. **Saddle-Verified Radical Voronoi Splitting (`_find_watershed_seeds`):** Keeps multiple distance-transform peaks inside a touching component only when the minimum distance along the joining segment drops below `0.78x` the weaker peak—then splits touching objects via their exact radical Voronoi boundary (`||p - c||^2 - r^2`), unaffected by radial texture gradients.
3. **Compact Edge Descriptor & Matcher (`describe_region`, `score_match`):**
   * **Color (65%):** Bhattacharyya similarity across a 24-bin HSV Hue histogram and 12×12 LAB `(a, b)` histogram.
   * **Texture (20%):** Vectorized 8-neighbor Local Binary Pattern (LBP) 16-bin histogram + Laplacian roughness.
   * **Shape (15%):** Cosine similarity on contour circularity ($4\pi A / P^2$) and bounding-box aspect ratio.
4. **Tight-Crop Reference Safeguard (`load_reference_templates`):** Uses saliency extraction when background margins exist and automatically switches to an elliptical center mask when an operator passes a tight crop.

---

## 6. Repository Structure

```text
guardex_ai/
├── kaggle_artifacts/
│   ├── steelds_yolo26.yaml                         # Ultralytics 2-class SteelDS config (steel, copper)
│   └── runs_yolo26/steelds_yolo26n_seg/
│       ├── args.yaml                               # Exact 20-epoch Kaggle training hyperparameters
│       ├── results.csv                             # Per-epoch box & mask P/R/mAP metrics
│       ├── results.png                             # Training curves
│       ├── confusion_matrix.png                    # Raw confusion matrix
│       ├── confusion_matrix_normalized.png         # Normalized confusion matrix
│       ├── BoxPR_curve.png                         # Bounding-box Precision-Recall curve
│       └── MaskPR_curve.png                        # Segmentation mask Precision-Recall curve
├── weights/
│   └── best.pt                                     # Trained YOLO26n-seg weights (6.58 MB)
├── task2_classical_detector/
│   ├── task2_classical_detector.py                 # Standalone zero-DL classical CV detector & matcher
│   ├── task2_classical_detector.ipynb              # Executed Task 2 walkthrough & 1-shot demo notebook
│   ├── README.md                                   # Task 2 focused guide
│   ├── input_apples_oranges.jpg                    # Input test scene (5 apples, 4 oranges)
│   └── output_apples_oranges_detected.jpg          # Annotated classical detection output
├── steelds_kaggle_notebook.ipynb                   # Full Kaggle training, stress-test & export notebook
├── guardex_local_runner.ipynb                      # Local macOS MPS/CPU inference runner (with OpenCV fallback)
├── steelds_dataset_loader.ipynb                    # SteelDS dataset explorer & calibration validator
├── requirements.txt                                # Python dependencies
└── README.md                                       # Project documentation
```
*(Large local `.mp4` videos, `.zip` bundles, and generated output videos in `outputs/` are excluded via `.gitignore`.)*

---

## 7. Quickstart & Usage

### 1. Environment Setup
```bash
git clone https://github.com/HIMpcgithub3000/guardex_ai.git
cd guardex_ai
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Task 1 — Conveyor Belt Analytics (Kaggle Training & Local Runner)
* **Train & Evaluate on Kaggle:** Upload [`steelds_kaggle_notebook.ipynb`](steelds_kaggle_notebook.ipynb) to Kaggle with **Internet → ON** and **Accelerator → GPU**, then run Cells 1–21 to train `yolo26n-seg.pt`, run stress tests, and export weights (`guardex_ai_bundle.zip`).
* **Run Locally on macOS (MPS / CPU):**
  ```bash
  jupyter notebook guardex_local_runner.ipynb
  ```
  *(Automatically locates `weights/best.pt` or unpacks downloaded Kaggle bundles and runs live counting + speed estimation, falling back to the classical OpenCV detector if weights are omitted.)*

### 3. Task 2 — Zero-Shot Classical CV Detector (No DL / Edge CPU)
```bash
# Unsupervised 2-prototype discovery (~28 ms on CPU)
python3 task2_classical_detector/task2_classical_detector.py

# 1-shot product matching using operator crop(s)
python3 task2_classical_detector/task2_classical_detector.py \
  --image task2_classical_detector/input_apples_oranges.jpg \
  --ref Apple=ref_apple.jpg \
  --ref Orange=ref_orange.jpg \
  --threshold 0.58

# Or explore the executed visual walkthrough notebook
jupyter notebook task2_classical_detector/task2_classical_detector.ipynb
```

---

## 8. References

1. **SteelDS Dataset:** Industrial overhead conveyor benchmark — [Zenodo Record 20271102](https://zenodo.org/records/20271102).
2. **Ultralytics YOLO26 & ByteTrack:** Real-time instance segmentation & multi-object tracking — [Ultralytics Docs](https://docs.ultralytics.com/).
3. **Lucas-Kanade Optical Flow & Shi-Tomasi Corners:** Sparse pyramidal motion tracking on masked bare conveyor surfaces (`cv2.calcOpticalFlowPyrLK`, `cv2.goodFeaturesToTrack`).
4. **Classical Shape, Color & Texture Features:** CIE LAB chromaticity, HSV histograms, 8-neighbor Local Binary Patterns (LBP), and Laguerre/radical Voronoi instance splitting (`OpenCV` + `NumPy`).
