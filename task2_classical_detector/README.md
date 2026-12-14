# Task 2 — Zero-Shot Classical CV Detector (Edge-Ready)

A lightweight, **zero-deep-learning** object finder and labeler for newly introduced products on a factory line when there is **no labelled data and no time to train a detector**.

> **Strictly Classical Computer Vision:** Uses only **OpenCV** (`cv2`) and **NumPy**—no YOLO, SSD, Faster R-CNN, DETR, SAM, Grounding DINO, OWL-ViT, or VLMs.

## How It Works
1. **Search the Image (`propose_regions`):**
   - Computes background color from a 12 px border median in **CIE LAB** space and scores pixel saliency using weighted chromatic distance ($\Delta a, b + 0.35\,\Delta L$) so soft surface shadows are suppressed.
   - Thresholds with Otsu + morphology, fills stem/glint holes, finds smoothed distance-transform peaks verified by a **saddle-point waist check**, and splits touching objects along their exact **radical Voronoi axis**.
2. **Describe Each Region (`describe_region`):**
   - **Color:** 24-bin HSV Hue histogram, 12×12 LAB $(a,b)$ histogram, and mean LAB chroma.
   - **Texture:** Vectorized 8-neighbor **Local Binary Pattern (LBP)** 16-bin histogram + Laplacian roughness (captures smooth waxy apple skin vs. dimpled orange peel).
   - **Shape:** Contour circularity ($4\pi A / P^2$) and bounding-box aspect ratio.
3. **Decide What Counts as a Match (`score_match` & Prototypes):**
   - Scores each region against reference descriptors in $[0, 1]$ using weighted **Bhattacharyya histogram similarity** (color + LBP texture) and **cosine shape similarity**.
   - Works in both **1-shot template mode** (`--ref Apple=crop.jpg`) and **unsupervised 2-prototype discovery mode** (farthest-pair initialization + NumPy k-means when no labels exist at all).

## Quick Run
```bash
# Unsupervised auto-discovery on input_apples_oranges.jpg (~32 ms on CPU)
python3 task2_classical_detector.py

# Or 1-shot matching from operator crop(s)
python3 task2_classical_detector.py --ref Apple=ref_apple.jpg --ref Orange=ref_orange.jpg --threshold 0.58
```

## Files
- `task2_classical_detector.py` — Standalone edge-ready detector & matcher (`cv2` + `numpy` only).
- `task2_classical_detector.ipynb` — Executed walkthrough visualizing proposals, descriptors, 1-shot matching, and outputs.
- `input_apples_oranges.jpg` — Input test image (5 apples, 4 oranges, close pairs, soft shadows).
- `output_apples_oranges_detected.jpg` — Annotated output image with class labels, confidence scores, and counts.
