# Guardex AI — Real-Time Conveyor Belt Counting, Object Speed & Belt Speed

Real-time industrial computer vision pipeline built on **SteelDS** ([Zenodo 20271102](https://zenodo.org/records/20271102)) to estimate three live metrics from an overhead conveyor CCTV feed:

1. **Objects Passed:** Cumulative count across a virtual counting line (with track-ID hysteresis to prevent double-counting when the belt stops).
2. **Speed of Each Object (`m/s`):** Per-track velocity smoothed over a sliding 8-frame window using calibrated `1.0 m` inner belt boundaries (`meters_per_pixel`).
3. **Speed of the Belt Itself (`m/s`):** Independent Shi-Tomasi + Lucas-Kanade optical flow computed exclusively on the **foreground-masked bare belt surface**, handling empty gaps, glare, slowdowns, and full stops (`STOPPED` / `SLOW` / `MOVING`).

## Notebooks & Files
- `steelds_kaggle_notebook.ipynb` — Complete Kaggle pipeline: resumable Zenodo downloader, belt calibration, illumination-robust OpenCV baseline + stress test, **YOLO26 (`yolo26n-seg.pt`)** training on `a1` polygon labels, real-time `YOLO26-seg + ByteTrack + Optical Flow` inference, and Cell 21 weight exporter (`guardex_ai_bundle.zip`).
- `guardex_local_runner.ipynb` — Local macOS (Apple Silicon `mps` / `cpu`) runner that unpacks `guardex_ai_bundle.zip` or `best.pt` into `weights/best.pt` and runs inference on local clips or custom videos (with OpenCV fallback if weights are not yet present).
- `steelds_dataset_loader.ipynb` — Dataset explorer, belt calibration validator, and `SteelDSDataset` frame streamer.
- `requirements.txt` — Python dependencies.

## Workflow: Train on Kaggle, Run Locally on Mac
1. **Train on Kaggle:** Import `steelds_kaggle_notebook.ipynb`, turn **Internet -> ON** and **Accelerator -> GPU**, and run Cells 1–21.
2. **Download weights from Kaggle:** Download `guardex_ai_bundle.zip` (or `best.pt`) from Kaggle **Output** into `~/Downloads` (or the repo root).
3. **Run locally on Mac:**
   ```bash
   pip install -r requirements.txt
   jupyter notebook guardex_local_runner.ipynb
   ```
   Running the notebook automatically detects `guardex_ai_bundle.zip` / `best.pt` and places weights into `weights/best.pt` for repeated local runs.

## Trained YOLO26-seg Results (`SteelDS` `a1`, 20 Epochs on Kaggle)
- **Weights:** `weights/best.pt` (`6.58 MB`)
- **Box Precision / Recall:** `92.7%` / `92.0%`
- **Box mAP@50 / mAP@50-95:** `96.4%` / `92.6%`
- **Mask Precision / Recall:** `92.8%` / `92.0%`
- **Mask mAP@50 / mAP@50-95:** `96.1%` / `86.0%`
- **Plots & Curves:** `kaggle_artifacts/runs_yolo26/steelds_yolo26n_seg/results.png`, `confusion_matrix_normalized.png`, `BoxPR_curve.png`, `MaskPR_curve.png`
