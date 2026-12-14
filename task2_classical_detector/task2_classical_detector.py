"""Classical Computer Vision Detector & Matcher (Zero Deep Learning / Edge-Ready).

Searches an image for candidate object regions using shadow-robust LAB color-contrast
proposals + distance-transform watershed splitting, describes each region using
compact color (HSV/LAB histograms), texture (8-neighbor Local Binary Patterns),
and geometric shape features, and matches regions against 1-shot reference templates
(or unsupervised prototype discovery when no reference templates are provided).
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class RegionProposal:
    bbox: tuple[int, int, int, int]  # (x, y, w, h)
    mask: np.ndarray                 # uint8 ROI mask (h, w) in {0, 255}
    area: int
    circularity: float
    aspect_ratio: float


def resize_for_edge(image_bgr: np.ndarray, max_side: int = 800) -> tuple[np.ndarray, float]:
    """Resize image so longest side <= max_side for fast edge CPU inference."""
    h, w = image_bgr.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        new_size = (int(round(w * scale)), int(round(h * scale)))
        return cv2.resize(image_bgr, new_size, interpolation=cv2.INTER_AREA), scale
    return image_bgr.copy(), 1.0


def _find_watershed_seeds(comp_mask: np.ndarray, saddle_ratio: float = 0.78) -> list[tuple[int, int]]:
    """Find true object centers inside a binary component via smoothed distance peaks + saddle check."""
    dist = cv2.distanceTransform(comp_mask, cv2.DIST_L2, 5)
    max_d = float(dist.max())
    if max_d < 12.0:
        return []

    dist_s = cv2.GaussianBlur(dist, (9, 9), 0)
    k = max(15, int(round(max_d * 0.55)) | 1)
    is_peak = (dist_s >= cv2.dilate(dist_s, np.ones((k, k), np.uint8)) - 1e-5) & (dist_s >= max(14.0, 0.42 * max_d))

    # Extract connected peak plateaus and sort strongest-first
    n_pk, _, stats_pk, cent_pk = cv2.connectedComponentsWithStats(is_peak.astype(np.uint8) * 255)
    candidates = []
    for p in range(1, n_pk):
        cx, cy = int(round(cent_pk[p][0])), int(round(cent_pk[p][1]))
        cy = min(max(cy, 0), dist.shape[0] - 1)
        cx = min(max(cx, 0), dist.shape[1] - 1)
        candidates.append((float(dist[cy, cx]), cx, cy))
    candidates.sort(reverse=True)

    # Keep a second peak only if there is a genuine waist (saddle drop) between peaks
    kept: list[tuple[int, int, float]] = []
    for val, cx, cy in candidates:
        is_distinct = True
        for kx, ky, kval in kept:
            n_pts = max(int(np.hypot(cx - kx, cy - ky)), 10)
            xs = np.round(np.linspace(kx, cx, n_pts)).astype(int)
            ys = np.round(np.linspace(ky, cy, n_pts)).astype(int)
            saddle = float(dist[ys, xs].min())
            if saddle >= saddle_ratio * min(val, kval):
                is_distinct = False
                break
        if is_distinct:
            kept.append((cx, cy, val))
    return [(cx, cy) for cx, cy, _ in kept]


def propose_regions(
    image_bgr: np.ndarray,
    min_area: int = 900,
) -> tuple[list[RegionProposal], np.ndarray]:
    """Search image for candidate objects using border-referenced LAB chroma + saddle watershed."""
    blurred = cv2.GaussianBlur(image_bgr, (5, 5), 0)
    lab = cv2.cvtColor(blurred, cv2.COLOR_BGR2LAB).astype(np.float32)

    # Estimate dominant background LAB from 12px image borders (robust to soft shadows)
    border = np.concatenate([
        lab[:12, :].reshape(-1, 3),
        lab[-12:, :].reshape(-1, 3),
        lab[:, :12].reshape(-1, 3),
        lab[:, -12:].reshape(-1, 3),
    ], axis=0)
    bg_lab = np.median(border, axis=0)

    # Weight chroma distance (a, b) higher than luminance (L) to suppress shadows
    dl = np.abs(lab[:, :, 0] - bg_lab[0]) * 0.35
    dab = np.hypot(lab[:, :, 1] - bg_lab[1], lab[:, :, 2] - bg_lab[2])
    saliency = np.clip(dab + dl, 0, 255).astype(np.uint8)

    _, fg = cv2.threshold(saliency, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8), iterations=1)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8), iterations=1)

    # Fill internal holes (e.g., stems or specular highlights) before shape/watershed analysis
    ext_cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    fg_filled = np.zeros_like(fg)
    cv2.drawContours(fg_filled, ext_cnts, -1, 255, thickness=-1)

    proposals: list[RegionProposal] = []
    n_comp, comp_labels, comp_stats, _ = cv2.connectedComponentsWithStats(fg_filled)
    for cid in range(1, n_comp):
        c_area = int(comp_stats[cid, cv2.CC_STAT_AREA])
        if c_area < min_area:
            continue
        cx, cy, cw, ch = [int(v) for v in comp_stats[cid, :4]]
        pad = 4
        x0, y0 = max(0, cx - pad), max(0, cy - pad)
        x1, y1 = min(fg_filled.shape[1], cx + cw + pad), min(fg_filled.shape[0], cy + ch + pad)

        comp_mask = ((comp_labels[y0:y1, x0:x1] == cid).astype(np.uint8)) * 255
        dist = cv2.distanceTransform(comp_mask, cv2.DIST_L2, 5)
        seeds = _find_watershed_seeds(comp_mask)

        if len(seeds) <= 1:
            inst_masks = [comp_mask]
        else:
            # Split touching objects along their exact radical axis (Power / Laguerre Voronoi)
            # d^2(p, c_k) - r_k^2 cuts strictly through the contact waist even for unequal radii
            yy, xx = np.indices(comp_mask.shape, dtype=np.float32)
            power_dists = np.stack([
                (xx - float(sx)) ** 2 + (yy - float(sy)) ** 2 - float(dist[sy, sx]) ** 2
                for sx, sy in seeds
            ], axis=0)
            nearest = np.argmin(power_dists, axis=0)
            inst_masks = [((nearest == i) & (comp_mask > 0)).astype(np.uint8) * 255 for i in range(len(seeds))]

        for inst_mask in inst_masks:
            contours, _ = cv2.findContours(inst_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue
            cnt = max(contours, key=cv2.contourArea)
            area = int(cv2.contourArea(cnt))
            if area < min_area:
                continue
            perim = float(cv2.arcLength(cnt, True))
            circularity = (4.0 * np.pi * area / (perim * perim)) if perim > 0 else 0.0
            rx, ry, bw, bh = cv2.boundingRect(cnt)
            aspect = min(bw, bh) / max(bw, bh, 1)
            proposals.append(
                RegionProposal(
                    bbox=(x0 + rx, y0 + ry, bw, bh),
                    mask=inst_mask[ry : ry + bh, rx : rx + bw],
                    area=area,
                    circularity=circularity,
                    aspect_ratio=aspect,
                )
            )
    return proposals, fg_filled


def _compute_lbp_hist(gray_roi: np.ndarray, mask_roi: np.ndarray) -> np.ndarray:
    """Fast vectorized 8-neighbor Local Binary Pattern (LBP) texture histogram."""
    g = gray_roi.astype(np.int16)
    center = g[1:-1, 1:-1]
    offsets = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    lbp = np.zeros_like(center, dtype=np.uint8)
    for bit, (dy, dx) in enumerate(offsets):
        h_c, w_c = center.shape
        nbr = g[1 + dy : 1 + dy + h_c, 1 + dx : 1 + dx + w_c]
        lbp |= ((nbr >= center).astype(np.uint8) << bit)

    valid_mask = mask_roi[1:-1, 1:-1] > 0
    vals = lbp[valid_mask]
    hist, _ = np.histogram(vals, bins=16, range=(0, 256))
    hist = hist.astype(np.float32)
    s = hist.sum()
    return (hist / s) if s > 0 else hist


def describe_region(image_bgr: np.ndarray, prop: RegionProposal) -> dict[str, np.ndarray | float]:
    """Build a compact classical descriptor (HSV/LAB color + LBP texture + shape)."""
    x, y, w, h = prop.bbox
    roi_bgr = image_bgr[y : y + h, x : x + w]
    mask = prop.mask

    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB)
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)

    # 1. Color histogram (Hue + Saturation in HSV, plus a/b channels in LAB)
    h_hist = cv2.calcHist([hsv], [0], mask, [24], [0, 180]).flatten().astype(np.float32)
    h_hist /= max(h_hist.sum(), 1e-6)

    ab_hist = cv2.calcHist([lab], [1, 2], mask, [12, 12], [0, 256, 0, 256]).flatten().astype(np.float32)
    ab_hist /= max(ab_hist.sum(), 1e-6)

    # Mean & std of LAB a,b inside mask (very discriminative for red vs orange vs cartons)
    valid = mask > 0
    lab_mean = lab[valid].mean(axis=0).astype(np.float32)

    # 2. Texture histogram (LBP + normalized Laplacian variance)
    lbp_hist = _compute_lbp_hist(gray, mask) if min(w, h) >= 5 else np.zeros(16, dtype=np.float32)
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    roughness = float(lap[valid].std()) if valid.any() else 0.0

    # 3. Shape vector
    shape_vec = np.array([prop.circularity, prop.aspect_ratio], dtype=np.float32)

    return {
        "h_hist": h_hist,
        "ab_hist": ab_hist,
        "lab_mean": lab_mean,
        "lbp_hist": lbp_hist,
        "roughness": roughness,
        "shape": shape_vec,
    }


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    return float(np.dot(a, b) / (na * nb)) if na > 0 and nb > 0 else 0.0


def _bhattacharyya_sim(h1: np.ndarray, h2: np.ndarray) -> float:
    return float(np.sum(np.sqrt(np.maximum(h1, 0) * np.maximum(h2, 0))))


def score_match(desc: dict, ref_desc: dict) -> float:
    """Compute interpretable similarity in [0, 1] combining color, texture, and shape."""
    color_sim = 0.55 * _bhattacharyya_sim(desc["ab_hist"], ref_desc["ab_hist"]) + 0.45 * _bhattacharyya_sim(desc["h_hist"], ref_desc["h_hist"])
    texture_sim = _bhattacharyya_sim(desc["lbp_hist"], ref_desc["lbp_hist"])
    shape_sim = _cosine_sim(desc["shape"], ref_desc["shape"])
    return float(0.65 * color_sim + 0.20 * texture_sim + 0.15 * shape_sim)


def _mean_descriptor(group: list[dict]) -> dict:
    """Average descriptors across a discovered cluster for a noise-tolerant prototype."""
    h_hist = np.mean([d["h_hist"] for d in group], axis=0)
    h_hist /= max(float(h_hist.sum()), 1e-6)
    ab_hist = np.mean([d["ab_hist"] for d in group], axis=0)
    ab_hist /= max(float(ab_hist.sum()), 1e-6)
    lbp_hist = np.mean([d["lbp_hist"] for d in group], axis=0)
    lbp_hist /= max(float(lbp_hist.sum()), 1e-6)
    return {
        "h_hist": h_hist,
        "ab_hist": ab_hist,
        "lab_mean": np.mean([d["lab_mean"] for d in group], axis=0),
        "lbp_hist": lbp_hist,
        "roughness": float(np.mean([d["roughness"] for d in group])),
        "shape": np.mean([d["shape"] for d in group], axis=0),
    }


def auto_discover_two_prototypes(descriptors: list[dict]) -> dict[str, dict]:
    """Unsupervised 2-prototype discovery (zero labelled examples) using LAB chroma + Hue."""
    vecs = np.array([
        np.concatenate([d["lab_mean"][1:] / 25.0, d["h_hist"] * 2.0, d["lbp_hist"]])
        for d in descriptors
    ], dtype=np.float32)

    # Farthest-pair initialization + 10-step k-means (pure NumPy, zero external ML libs)
    dists = np.linalg.norm(vecs[:, None, :] - vecs[None, :, :], axis=2)
    i0, i1 = np.unravel_index(np.argmax(dists), dists.shape)
    c0, c1 = vecs[i0].copy(), vecs[i1].copy()
    for _ in range(10):
        assign = np.linalg.norm(vecs - c0, axis=1) <= np.linalg.norm(vecs - c1, axis=1)
        if assign.any():
            c0 = vecs[assign].mean(axis=0)
        if (~assign).any():
            c1 = vecs[~assign].mean(axis=0)

    assign = np.linalg.norm(vecs - c0, axis=1) <= np.linalg.norm(vecs - c1, axis=1)
    group_0 = [d for d, flag in zip(descriptors, assign) if flag]
    group_1 = [d for d, flag in zip(descriptors, assign) if not flag]
    if not group_0 or not group_1:
        proto = _mean_descriptor(descriptors)
        return {"Product": proto}

    proto_0, proto_1 = _mean_descriptor(group_0), _mean_descriptor(group_1)
    # Higher LAB 'a' relative to 'b' corresponds to red apples vs yellow-orange oranges
    score_0 = float(proto_0["lab_mean"][1] - proto_0["lab_mean"][2])
    score_1 = float(proto_1["lab_mean"][1] - proto_1["lab_mean"][2])
    if score_0 >= score_1:
        return {"Apple": proto_0, "Orange": proto_1}
    return {"Apple": proto_1, "Orange": proto_0}


def load_reference_templates(ref_args: list[str]) -> dict[str, dict]:
    """Load 1-shot reference crop images (`Label=path/to/crop.jpg`)."""
    templates = {}
    for spec in ref_args:
        label, path_str = spec.split("=", 1)
        img = cv2.imread(path_str)
        if img is None:
            raise FileNotFoundError(f"Could not read reference crop: {path_str}")
        h, w = img.shape[:2]
        # Use border-saliency proposal when background margin exists; otherwise fall back to center mask for tight crops
        props, _ = propose_regions(img, min_area=max(64, int(0.05 * h * w)))
        best_prop = max(props, key=lambda p: p.area) if props else None
        if best_prop is None or best_prop.area < int(0.20 * h * w):
            yy, xx = np.ogrid[:h, :w]
            ell_mask = ((((xx - w * 0.5) / max(w * 0.45, 1.0)) ** 2 + ((yy - h * 0.5) / max(h * 0.45, 1.0)) ** 2) <= 1.0).astype(np.uint8) * 255
            best_prop = RegionProposal((0, 0, w, h), ell_mask, int((ell_mask > 0).sum()), 1.0, min(w, h) / max(w, h, 1))
        templates[label] = describe_region(img, best_prop)
    return templates


def run_classical_detection(
    image_path: Path,
    out_path: Path,
    ref_templates: dict[str, dict] | None = None,
    match_threshold: float = 0.58,
    max_side: int = 800,
) -> dict:
    """Detect and label all objects using pure classical CV."""
    raw = cv2.imread(str(image_path))
    if raw is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    t0 = time.perf_counter()
    proc, _ = resize_for_edge(raw, max_side=max_side)
    proposals, fg_mask = propose_regions(proc)
    descriptors = [describe_region(proc, p) for p in proposals]

    if not descriptors:
        raise RuntimeError("No candidate objects found.")

    if ref_templates is None:
        ref_templates = auto_discover_two_prototypes(descriptors)

    palette = {
        "Apple": (40, 40, 235),   # Red-ish BGR
        "Orange": (0, 145, 255),  # Orange BGR
    }
    vis = proc.copy()
    counts: dict[str, int] = {k: 0 for k in ref_templates}
    results = []

    for idx, (prop, desc) in enumerate(zip(proposals, descriptors), start=1):
        scores = {lbl: score_match(desc, tmpl) for lbl, tmpl in ref_templates.items()}
        best_lbl = max(scores, key=scores.get)
        best_score = scores[best_lbl]
        if best_score < match_threshold:
            continue

        counts[best_lbl] = counts.get(best_lbl, 0) + 1
        x, y, bw, bh = prop.bbox
        color = palette.get(best_lbl, (0, 220, 0))
        cv2.rectangle(vis, (x, y), (x + bw, y + bh), color, 2)
        tag = f"{best_lbl} #{counts[best_lbl]} ({best_score:.2f})"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
        ty = max(th + 6, y - 4)
        cv2.rectangle(vis, (x, ty - th - 6), (x + tw + 6, ty + 2), color, -1)
        cv2.putText(vis, tag, (x + 3, ty - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
        results.append({"id": idx, "label": best_lbl, "score": round(best_score, 3), "bbox": prop.bbox, "circularity": round(prop.circularity, 3)})

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    summary = " | ".join(f"{k}: {v}" for k, v in counts.items()) + f" | Total: {sum(counts.values())} | {elapsed_ms:.1f} ms"
    cv2.rectangle(vis, (8, 8), (min(vis.shape[1] - 8, 560), 40), (20, 20, 20), -1)
    cv2.putText(vis, summary, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), vis)
    return {"counts": counts, "total": sum(counts.values()), "elapsed_ms": elapsed_ms, "detections": results, "out_path": str(out_path)}


def main():
    parser = argparse.ArgumentParser(description="Classical CV Detector (Zero Deep Learning / Edge-Ready)")
    parser.add_argument("--image", type=Path, default=Path(__file__).parent / "input_apples_oranges.jpg")
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "output_apples_oranges_detected.jpg")
    parser.add_argument("--ref", action="append", default=[], help="Optional 1-shot reference crop: Label=path.jpg")
    parser.add_argument("--threshold", type=float, default=0.58)
    args = parser.parse_args()

    refs = load_reference_templates(args.ref) if args.ref else None
    report = run_classical_detection(args.image, args.out, ref_templates=refs, match_threshold=args.threshold)
    print(f"Detected {report['total']} objects in {report['elapsed_ms']:.1f} ms -> {report['counts']}")
    for d in report["detections"]:
        print(" ", d)
    print("Saved output:", report["out_path"])


if __name__ == "__main__":
    main()
