"""
Sandhangan-Aware Text-Line Segmentation of Kawi Inscription Images
via Projection Profiles and Connected-Component Reassignment.

4-Stage Classical Image Processing Pipeline:
  Stage 1: Media-aware channel/ROI extraction, morphological black-hat
           illumination normalization, and Sauvola adaptive binarization.
  Stage 2: Global deskewing via Horizontal Projection Profile (HPP) variance maximization.
  Stage 3: Core-line localization via size-filtered smoothed HPP.
  Stage 4: Sandhangan-aware Connected-Component (CC) reassignment with
           optional local min-projection splitting for vertically touching CCs.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes, gaussian_filter1d, uniform_filter
from scipy.signal import find_peaks


@dataclass
class Component:
    cc_id: int
    x1: int
    y1: int
    x2: int  # exclusive
    y2: int  # exclusive
    area: int
    cx: float
    cy: float

    @property
    def w(self) -> int:
        return self.x2 - self.x1

    @property
    def h(self) -> int:
        return self.y2 - self.y1


# ---------------------------------------------------------------------------
# Stage 1: Media-Aware Foreground Extraction & Adaptive Binarization
# ---------------------------------------------------------------------------

def resize_to_max_width(img_bgr: np.ndarray, max_width: int = 1800) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    if w <= max_width:
        return img_bgr.copy()
    scale = max_width / float(w)
    new_h = int(round(h * scale))
    return cv2.resize(img_bgr, (max_width, new_h), interpolation=cv2.INTER_AREA)


def _convex_roi_from_mask(mask: np.ndarray, erode_px: int = 10) -> np.ndarray:
    """Builds a clean convex inscription ROI mask from a coarse foreground/plate mask."""
    h, w = mask.shape
    # Close gaps caused by strokes bisecting the inked area or patina patches
    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (51, 51))
    closed = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, k_close)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    if num <= 1:
        roi = np.ones((h, w), dtype=bool)
    else:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        comp = (labels == largest).astype(np.uint8)
        contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hull = cv2.convexHull(max(contours, key=cv2.contourArea))
        roi_u8 = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(roi_u8, [hull], -1, 1, thickness=-1)
        roi = roi_u8 > 0

    if erode_px > 0:
        k_er = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * erode_px + 1, 2 * erode_px + 1))
        roi = cv2.erode(roi.astype(np.uint8), k_er) > 0
    return roi


def extract_channel_and_roi(
    img_bgr: np.ndarray,
    media: str,
    erode_px: int = 12,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns:
      I0: float32 array in [0, 1] with DARK strokes on BRIGHT background.
      roi: bool mask of the inscribed plate/ink interior.
    """
    h, w = img_bgr.shape[:2]

    if media == "estampage":
        lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
        a_chan = lab[:, :, 1].astype(np.float32)  # high = red ink, low = white strokes/paper
        a_blur = cv2.GaussianBlur(a_chan, (0, 0), sigmaX=3.0)
        a_u8 = np.clip(a_blur, 0, 255).astype(np.uint8)
        _, th = cv2.threshold(a_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        roi = _convex_roi_from_mask(th > 0, erode_px=erode_px)
        # Inside ROI, red ink is high a*, white strokes are low a* -> dark strokes on bright bg
        vals = a_chan[roi]
        lo, hi = np.percentile(vals, [1.0, 99.0])
        I0 = np.clip((a_chan - lo) / max(hi - lo, 1e-5), 0.0, 1.0)
        return I0.astype(np.float32), roi

    elif media == "copper":
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        # Detect plate vs uniform studio backdrop using both intensity difference from corners and color saturation
        p = max(10, min(h, w) // 35)
        corners = np.concatenate([
            gray[:p, :p].ravel(),
            gray[:p, -p:].ravel(),
            gray[-p:, :p].ravel(),
            gray[-p:, -p:].ravel(),
        ])
        bg_med = float(np.median(corners))
        bg_std = float(np.std(corners))
        diff = np.abs(cv2.GaussianBlur(gray, (0, 0), sigmaX=3.0) - bg_med)

        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        sat = hsv[:, :, 1].astype(np.float32)
        sat_corners = np.concatenate([
            sat[:p, :p].ravel(), sat[:p, -p:].ravel(),
            sat[-p:, :p].ravel(), sat[-p:, -p:].ravel(),
        ])
        sat_diff = np.abs(sat - float(np.median(sat_corners)))

        # Plate pixels differ from studio backdrop in luminance or saturation (or local texture)
        grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = cv2.GaussianBlur(np.hypot(grad_x, grad_y), (0, 0), sigmaX=5.0)

        plate_score = np.maximum(diff, np.maximum(sat_diff, grad_mag * 0.5))
        thr = max(12.0, 3.0 * bg_std)
        coarse = plate_score > thr
        # Clean tiny specks in backdrop before convex hull
        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        coarse = cv2.morphologyEx(coarse.astype(np.uint8), cv2.MORPH_OPEN, k_open) > 0
        roi = _convex_roi_from_mask(coarse, erode_px=erode_px)

        vals = gray[roi]
        lo, hi = np.percentile(vals, [1.0, 99.0])
        I0 = np.clip((gray - lo) / max(hi - lo, 1e-5), 0.0, 1.0)
        return I0.astype(np.float32), roi

    else:
        raise ValueError(f"Unknown media type: {media}")


def preprocess_and_binarize(
    I0: np.ndarray,
    roi: np.ndarray,
    blackhat_radius: int = 15,
    blur_sigma: float = 0.8,
    sauvola_window: int = 51,
    sauvola_k: float = 0.20,
    min_area: int = 12,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Illumination normalization via Morphological Black-Hat + Sauvola adaptive binarization.
    Returns:
      B: bool foreground mask (True = stroke)
      I_enh: float32 normalized dark-stroke image used for thresholding
    """
    # Fill exterior with interior median so closing doesn't bleed plate borders
    I_filled = I0.copy()
    med_bg = float(np.median(I0[roi]))
    I_filled[~roi] = med_bg

    if blur_sigma > 0:
        I_smooth = cv2.GaussianBlur(I_filled, (0, 0), sigmaX=blur_sigma)
    else:
        I_smooth = I_filled

    # Morphological Black-Hat: (I • S_r) - I -> isolates dark strokes from uneven lighting/patina
    ksize = 2 * blackhat_radius + 1
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    closed = cv2.morphologyEx(I_smooth, cv2.MORPH_CLOSE, se)
    bh = np.maximum(closed - I_smooth, 0.0)

    # Normalize black-hat inside ROI and invert so strokes are dark on bright flat background
    bh_vals = bh[roi]
    hi = float(np.percentile(bh_vals, 99.5))
    bh_norm = np.clip(bh / max(hi, 1e-5), 0.0, 1.0)
    I_enh = 1.0 - bh_norm
    I_enh[~roi] = 1.0

    # Sauvola adaptive threshold with dynamic R = 99th percentile local std inside ROI
    img64 = I_enh.astype(np.float64)
    mean = uniform_filter(img64, size=sauvola_window, mode="reflect")
    mean_sq = uniform_filter(img64 * img64, size=sauvola_window, mode="reflect")
    std = np.sqrt(np.maximum(mean_sq - mean * mean, 0.0))
    R_dyn = max(float(np.percentile(std[roi], 99.0)), 1e-5)
    thresh = mean * (1.0 + sauvola_k * (std / R_dyn - 1.0))
    B = (img64 < thresh) & roi

    # Clean only tiny speckle noise & massive border blobs (keep real glyphs near margin!)
    roi_border = roi & ~(cv2.erode(roi.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(B.astype(np.uint8), connectivity=8)
    border_labels = set(np.unique(labels[roi_border])) - {0}
    max_border_w = int(0.30 * I0.shape[1])
    max_border_h = int(0.30 * I0.shape[0])

    clean = np.zeros_like(B, dtype=bool)
    for lbl in range(1, num):
        area = stats[lbl, cv2.CC_STAT_AREA]
        bw = stats[lbl, cv2.CC_STAT_WIDTH]
        bh_cc = stats[lbl, cv2.CC_STAT_HEIGHT]
        if area < min_area:
            continue
        if lbl in border_labels and (bw > max_border_w or bh_cc > max_border_h or area > 0.03 * roi.sum()):
            continue
        clean[labels == lbl] = True

    return clean, I_enh.astype(np.float32)


# ---------------------------------------------------------------------------
# Stage 2: Global Deskewing via HPP Variance Maximization
# ---------------------------------------------------------------------------

def rotate_image(img: np.ndarray, angle_deg: float, border_val=0) -> np.ndarray:
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
    interp = cv2.INTER_NEAREST if img.dtype == np.uint8 and img.max() <= 1 else cv2.INTER_LINEAR
    return cv2.warpAffine(img, M, (w, h), flags=interp, borderValue=border_val)


def estimate_skew_hpp(B: np.ndarray, max_angle: float = 5.0) -> float:
    """Coarse-to-fine search maximizing HPP variance."""
    b_u8 = B.astype(np.uint8)

    def score(angle: float) -> float:
        rot = rotate_image(b_u8, angle, border_val=0)
        hpp = rot.sum(axis=1, dtype=np.float64)
        return float(np.var(hpp))

    coarse_angles = np.arange(-max_angle, max_angle + 1e-6, 0.5)
    best_a = max(coarse_angles, key=score)

    fine_angles = np.arange(best_a - 0.5, best_a + 0.5 + 1e-6, 0.1)
    best_a = max(fine_angles, key=score)
    return float(best_a)


# ---------------------------------------------------------------------------
# Stage 3: Core-Line Localization via Size-Filtered HPP
# ---------------------------------------------------------------------------

def extract_components(B: np.ndarray) -> Tuple[np.ndarray, List[Component]]:
    num, labels, stats, centroids = cv2.connectedComponentsWithStats(B.astype(np.uint8), connectivity=8)
    comps: List[Component] = []
    for i in range(1, num):
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        w = int(stats[i, cv2.CC_STAT_WIDTH])
        h = int(stats[i, cv2.CC_STAT_HEIGHT])
        area = int(stats[i, cv2.CC_STAT_AREA])
        cx, cy = float(centroids[i][0]), float(centroids[i][1])
        comps.append(Component(i, x, y, x + w, y + h, area, cx, cy))
    return labels, comps


def estimate_base_height(comps: List[Component], img_h: int, img_w: int) -> float:
    """
    Area-weighted median height of single-glyph-scale connected components
    (excluding tiny speckles and huge merged/border blobs).
    """
    valid = [
        c for c in comps
        if c.area >= 20 and c.h < 0.18 * img_h and c.w < 0.15 * img_w
    ]
    if not valid:
        valid = [c for c in comps if c.area >= 15]
    heights = np.array([c.h for c in valid], dtype=np.float64)
    areas = np.array([c.area for c in valid], dtype=np.float64)
    order = np.argsort(heights)
    heights = heights[order]
    cum_area = np.cumsum(areas[order])
    idx = int(np.searchsorted(cum_area, 0.5 * cum_area[-1]))
    return float(heights[min(idx, len(heights) - 1)])


def localize_core_lines(
    B: np.ndarray,
    labels: np.ndarray,
    comps: List[Component],
    h_m: float,
    alpha_min: float = 0.45,
    alpha_max: float = 1.65,
) -> Dict:
    """
    Computes core-filtered smoothed HPP and detects line peaks, core bands, and valleys.
    """
    H_img, W_img = B.shape
    raw_hpp = B.sum(axis=1, dtype=np.float64)

    # Filter CCs to core-scale bodies (excluding small floating sandhangan & tall multi-line collisions)
    core_ids = {
        c.cc_id for c in comps
        if alpha_min * h_m <= c.h <= alpha_max * h_m and c.w < 0.25 * W_img
    }
    B_core = np.isin(labels, list(core_ids)) if core_ids else B
    core_hpp = B_core.sum(axis=1, dtype=np.float64)

    # First estimate nominal inter-line spacing dy_est from lightly smoothed raw HPP autocorrelation
    raw_light = gaussian_filter1d(raw_hpp, sigma=max(2.0, 0.12 * h_m))
    h_zero = raw_light - raw_light.mean()
    ac = np.correlate(h_zero, h_zero, mode="full")[H_img - 1:]
    min_lag = int(max(18, round(1.10 * h_m)))
    max_lag = int(min(H_img // 2, round(4.0 * h_m)))
    if max_lag > min_lag + 2:
        ac_peaks, _ = find_peaks(ac[min_lag:max_lag])
        if len(ac_peaks) > 0:
            dy_est = float(min_lag + ac_peaks[0])
        else:
            dy_est = 1.8 * h_m
    else:
        dy_est = 1.8 * h_m

    # Smooth core HPP gently enough to preserve tightly-spaced lines while suppressing sandhangan ripples
    sigma_h = max(2.5, min(0.22 * h_m, 0.16 * dy_est))
    H_smooth = gaussian_filter1d(core_hpp, sigma=sigma_h)

    min_dist = max(12, int(round(0.62 * dy_est)))
    prom = 0.15 * float(H_smooth.max())
    height_thr = 0.15 * float(H_smooth.max())
    peaks, _ = find_peaks(H_smooth, distance=min_dist, prominence=prom, height=height_thr)

    # Core bands around each peak (bounded by half-maximum width and +/- 0.45 * min(h_m, 0.6*dy_est))
    core_bands: List[Tuple[int, int]] = []
    half_band = int(round(min(0.48 * h_m, 0.30 * dy_est)))
    for p in peaks:
        half_val = 0.5 * H_smooth[p]
        top = p
        while top > max(0, p - half_band) and H_smooth[top] >= half_val:
            top -= 1
        bot = p
        while bot < min(H_img - 1, p + half_band) and H_smooth[bot] >= half_val:
            bot += 1
        core_bands.append((int(top), int(bot)))

    # Inter-line valleys between consecutive peaks
    valleys: List[int] = []
    for k in range(len(peaks) - 1):
        seg = H_smooth[peaks[k]:peaks[k + 1] + 1]
        v = int(peaks[k] + np.argmin(seg))
        valleys.append(v)

    return {
        "raw_hpp": raw_hpp,
        "core_hpp": core_hpp,
        "H_smooth": H_smooth,
        "dy_est": dy_est,
        "peaks": peaks.tolist(),
        "core_bands": core_bands,
        "valleys": valleys,
    }


# ---------------------------------------------------------------------------
# Stage 4: Baselines & Sandhangan-Aware CC Reassignment (+ Optional 2A Split)
# ---------------------------------------------------------------------------

def assign_baseline_naive_hpp(
    B: np.ndarray,
    comps: List[Component],
    valleys: List[int],
) -> Dict:
    """
    Baseline 1: Rigid horizontal cuts at inter-line valleys v_k.
    Counts how many connected components are physically sliced by cut lines.
    """
    H_img, W_img = B.shape
    K = len(valleys) + 1
    bounds = [0] + valleys + [H_img]
    line_map = np.zeros((H_img, W_img), dtype=np.int32)
    for k in range(K):
        y1, y2 = bounds[k], bounds[k + 1]
        line_map[y1:y2, :] = np.where(B[y1:y2, :], k + 1, 0)

    sliced_ccs = 0
    for c in comps:
        for v in valleys:
            if c.y1 < v < c.y2:
                sliced_ccs += 1
                break

    return {
        "line_map": line_map,
        "sliced_ccs": sliced_ccs,
        "bounds": bounds,
    }


def assign_baseline_centroid_cc(
    labels: np.ndarray,
    comps: List[Component],
    peaks: List[int],
) -> Dict:
    """
    Baseline 2: Assign each whole CC to the nearest line peak by vertical centroid distance.
    """
    peaks_arr = np.array(peaks, dtype=np.float64)
    cc_to_line: Dict[int, int] = {}
    line_map = np.zeros_like(labels, dtype=np.int32)
    for c in comps:
        k = int(np.argmin(np.abs(peaks_arr - c.cy)))
        cc_to_line[c.cc_id] = k
        line_map[labels == c.cc_id] = k + 1
    return {
        "line_map": line_map,
        "cc_to_line": cc_to_line,
    }


def assign_sandhangan_aware(
    B: np.ndarray,
    labels: np.ndarray,
    comps: List[Component],
    peaks: List[int],
    core_bands: List[Tuple[int, int]],
    valleys: List[int],
    h_m: float,
    tau_tall: float = 1.65,
    tau_core: float = 0.50,
    w_v: float = 1.0,
    w_x: float = 0.7,
    w_c: float = 0.1,
    enable_split: bool = True,
    gamma_split: float = 0.25,
) -> Dict:
    """
    Proposed Method:
      Class 1: Core Anchor CCs -> directly assigned to unique overlapping core band.
      Class 2 (Optional 2A): Vertically touching multi-line CCs -> split locally at
               minimum horizontal cross-section inside the valley window.
      Class 3: Floating / inter-line CCs (sandhangan & detached pasangan) -> reassigned
               via anchor edge-to-edge vertical gap + horizontal overlap cost.
    """
    K = len(peaks)
    H_img, W_img = B.shape

    # Step 4.1: Optional 2A splitting of vertically touching multi-line CCs
    B_work = B.copy()
    split_events: List[Tuple[int, int, int, int]] = []  # (x1, x2, y_split, k)

    if enable_split and K >= 2:
        for c in comps:
            if c.h <= tau_tall * h_m:
                continue
            # Find all adjacent pairs (k, k+1) whose core bands this tall CC intrudes into
            for k in range(K - 1):
                _, bot_k = core_bands[k]
                top_next, _ = core_bands[k + 1]
                if c.y1 < bot_k and c.y2 > top_next:
                    # Valley search window between core band k and core band k+1
                    wy1 = max(c.y1 + 2, min(bot_k, valleys[k] - int(0.35 * h_m)))
                    wy2 = min(c.y2 - 2, max(top_next, valleys[k] + int(0.35 * h_m)))
                    if wy2 <= wy1:
                        wy1 = max(c.y1 + 2, valleys[k] - 4)
                        wy2 = min(c.y2 - 2, valleys[k] + 4)
                    if wy2 > wy1:
                        submask = (labels[wy1:wy2 + 1, c.x1:c.x2] == c.cc_id)
                        row_counts = submask.sum(axis=1).astype(np.float64)
                        ys = np.arange(wy1, wy2 + 1, dtype=np.float64)
                        cost = row_counts + gamma_split * np.abs(ys - valleys[k])
                        y_split = int(ys[int(np.argmin(cost))])
                        # Clear 2-pixel cut row inside just this CC
                        cc_slice = (labels[y_split:min(H_img, y_split + 2), c.x1:c.x2] == c.cc_id)
                        B_work[y_split:min(H_img, y_split + 2), c.x1:c.x2][cc_slice] = False
                        split_events.append((c.x1, c.x2, y_split, k))

    # Re-label after optional splitting
    if split_events:
        labels_work, comps_work = extract_components(B_work)
    else:
        labels_work, comps_work = labels, comps

    # Step 4.2: Classify Core Anchors vs True Floating Inter-Line CCs
    anchors: List[List[Component]] = [[] for _ in range(K)]
    cc_to_line: Dict[int, int] = {}
    cc_role: Dict[int, str] = {}
    floating: List[Component] = []

    for c in comps_work:
        overlaps = []
        in_band = -1
        for k, (yt, yb) in enumerate(core_bands):
            inter = max(0, min(c.y2, yb) - max(c.y1, yt))
            overlaps.append(inter / max(c.h, 1))
            if yt <= c.cy <= yb:
                in_band = k
        best_k = int(np.argmax(overlaps))
        best_ov = overlaps[best_k]

        if in_band >= 0:
            # Centroid lies strictly inside core band -> core anchor (never misassigned across lines)
            cc_to_line[c.cc_id] = in_band
            cc_role[c.cc_id] = "anchor"
            anchors[in_band].append(c)
        elif best_ov >= 0.30:
            # Substantial vertical overlap with a unique core band -> core anchor
            cc_to_line[c.cc_id] = best_k
            cc_role[c.cc_id] = "anchor"
            anchors[best_k].append(c)
        else:
            # Truly sits in the inter-line gap -> floating sandhangan / detached pasangan
            floating.append(c)

    # Step 4.3: Sandhangan-Aware Reassignment for Floating CCs
    peaks_arr = np.array(peaks, dtype=np.float64)
    reassigned_diff_from_centroid = 0

    for c in floating:
        # Determine candidate adjacent line(s) bracketing c.cy
        if c.cy <= peaks[0]:
            # Above first line
            cand_lines = [0]
        elif c.cy >= peaks[-1]:
            # Below last line
            cand_lines = [K - 1]
        else:
            # Find k such that peaks[k] <= c.cy < peaks[k+1]
            k_above = int(np.searchsorted(peaks_arr, c.cy) - 1)
            k_above = max(0, min(K - 2, k_above))
            cand_lines = [k_above, k_above + 1]

        best_m = cand_lines[0]
        best_cost = float("inf")

        for m in cand_lines:
            # Search local anchors in line m within horizontal window |cx - ax| <= 2.5 * h_m
            local_anchors = [a for a in anchors[m] if abs(c.cx - a.cx) <= 2.5 * h_m]
            if not local_anchors:
                local_anchors = anchors[m]

            if not local_anchors:
                cost_m = abs(c.cy - peaks[m]) / max(h_m, 1.0)
            else:
                cost_m = float("inf")
                for a in local_anchors:
                    # Edge-to-edge vertical gap
                    if c.cy >= a.cy:
                        # Floating CC sits below anchor a (e.g., suku / pasangan)
                        gv = max(0.0, float(c.y1 - a.y2))
                    else:
                        # Floating CC sits above anchor a (e.g., wulu / pepet / anusvara)
                        gv = max(0.0, float(a.y1 - c.y2))

                    # Horizontal overlap & gap
                    x_inter = max(0, min(c.x2, a.x2) - max(c.x1, a.x1))
                    ov_x = x_inter / max(float(c.w), 1.0)
                    gx = max(0.0, float(c.x1 - a.x2), float(a.x1 - c.x2)) / max(h_m, 1.0)
                    dcx = abs(c.cx - a.cx) / max(h_m, 1.0)

                    pair_cost = w_v * (gv / max(h_m, 1.0)) + w_x * (1.0 - ov_x + gx) + w_c * dcx
                    if pair_cost < cost_m:
                        cost_m = pair_cost

            if cost_m < best_cost:
                best_cost = cost_m
                best_m = m

        cc_to_line[c.cc_id] = best_m
        cc_role[c.cc_id] = "floating"

        centroid_k = int(np.argmin(np.abs(peaks_arr - c.cy)))
        if best_m != centroid_k:
            reassigned_diff_from_centroid += 1

    # Build final pixel line_map
    line_map = np.zeros((H_img, W_img), dtype=np.int32)
    for cid, k in cc_to_line.items():
        line_map[labels_work == cid] = k + 1

    return {
        "B_work": B_work,
        "labels": labels_work,
        "comps": comps_work,
        "line_map": line_map,
        "cc_to_line": cc_to_line,
        "cc_role": cc_role,
        "n_anchors": sum(len(a) for a in anchors),
        "n_floating": len(floating),
        "n_splits": len(split_events),
        "split_events": split_events,
        "reassigned_diff_from_centroid": reassigned_diff_from_centroid,
    }


def extract_masked_lines(
    img_bgr: np.ndarray,
    line_map: np.ndarray,
    K: int,
    pad: int = 8,
) -> List[np.ndarray]:
    """
    Extracts component-masked line strips from the deskewed image,
    replacing intruding pixels from neighboring lines with local median background.
    """
    H_img, W_img = line_map.shape
    strips: List[np.ndarray] = []
    for k in range(1, K + 1):
        mask_k = (line_map == k)
        if not np.any(mask_k):
            continue
        ys, xs = np.where(mask_k)
        y1 = max(0, int(ys.min()) - pad)
        y2 = min(H_img, int(ys.max()) + pad + 1)
        x1 = max(0, int(xs.min()) - pad)
        x2 = min(W_img, int(xs.max()) + pad + 1)

        crop = img_bgr[y1:y2, x1:x2].copy()
        crop_lm = line_map[y1:y2, x1:x2]
        other_lines = (crop_lm > 0) & (crop_lm != k)
        if np.any(other_lines):
            # Dilate intruder mask slightly to cover anti-aliased stroke halo
            dil = cv2.dilate(other_lines.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            bg_mask = (crop_lm == 0)
            if np.any(bg_mask):
                bg_color = np.median(crop[bg_mask], axis=0).astype(crop.dtype)
                crop[dil] = bg_color
        strips.append(crop)
    return strips
