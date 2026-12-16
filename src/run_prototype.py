"""
Run the 4-stage Kawi text-line segmentation prototype on the 6 approved inscriptions
(3 copper plates + 3 estampages) and generate diagnostic plots and metrics.
"""

import json
import os
from pathlib import Path
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from segment import (
    assign_baseline_centroid_cc,
    assign_baseline_naive_hpp,
    assign_sandhangan_aware,
    estimate_base_height,
    estimate_skew_hpp,
    extract_channel_and_roi,
    extract_components,
    extract_masked_lines,
    localize_core_lines,
    preprocess_and_binarize,
    resize_to_max_width,
    rotate_image,
)


DATASET = [
    ("pabuharan", "copper", "data/copper/pabuharan_ind_ch_57.png", 6),
    ("sobhamrta", "copper", "data/copper/sobhamrta_mss_jav_106.png", 6),
    ("laguna", "copper", "data/copper/laguna_cg2022-003.png", 10),
    ("maribong", "estampage", "data/estampage/maribong_kern_e55.jpg", 6),
    ("airkali", "estampage", "data/estampage/airkali_kern_e34.jpg", 9),
    ("kwak1", "estampage", "data/estampage/kwak1_kern_e6.jpg", 17),
]

PALETTE = np.array([
    [230, 25, 75],    # red
    [60, 180, 75],    # green
    [0, 130, 200],    # blue
    [245, 130, 48],   # orange
    [145, 30, 180],   # purple
    [70, 240, 240],   # cyan
    [240, 50, 230],   # magenta
    [210, 245, 60],   # lime
    [0, 128, 128],    # teal
    [250, 190, 212],  # pink
], dtype=np.uint8)


def colorize_line_map(img_bgr: np.ndarray, line_map: np.ndarray, alpha: float = 0.65) -> np.ndarray:
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    out = rgb.copy()
    fg = line_map > 0
    if np.any(fg):
        colors = PALETTE[(line_map[fg] - 1) % len(PALETTE)].astype(np.float32)
        out[fg] = (1.0 - alpha) * rgb[fg] + alpha * colors
    return np.clip(out, 0, 255).astype(np.uint8)


def run_single(name: str, media: str, path: str, gt_lines: int, out_dir: Path) -> dict:
    img_raw = cv2.imread(path)
    if img_raw is None:
        raise FileNotFoundError(path)

    img = resize_to_max_width(img_raw, max_width=1800)

    # Stage 1: Channel, ROI (proportional inward margin to clip beveled plate/ink rim), Black-Hat + Sauvola
    erode_px = max(12, int(round(0.022 * min(img.shape[:2]))))
    I0, roi = extract_channel_and_roi(img, media=media, erode_px=erode_px)
    B, I_enh = preprocess_and_binarize(
        I0, roi,
        blackhat_radius=12,
        blur_sigma=0.8,
        sauvola_window=45,
        sauvola_k=0.25,
        min_area=12,
    )

    # Stage 2: Global Deskewing via HPP Variance Maximization
    skew_deg = estimate_skew_hpp(B, max_angle=5.0)
    B_desk = rotate_image(B.astype(np.uint8), skew_deg, border_val=0) > 0
    img_desk = rotate_image(img, skew_deg, border_val=(0, 0, 0))

    # Stage 3: Core-Line Localization via Size-Filtered HPP
    labels, comps = extract_components(B_desk)
    h_m = estimate_base_height(comps, B_desk.shape[0], B_desk.shape[1])
    loc = localize_core_lines(B_desk, labels, comps, h_m)
    peaks = loc["peaks"]
    valleys = loc["valleys"]
    core_bands = loc["core_bands"]
    K = len(peaks)

    # Stage 4: Compare Baselines vs Proposed
    base1 = assign_baseline_naive_hpp(B_desk, comps, valleys)
    base2 = assign_baseline_centroid_cc(labels, comps, peaks)
    prop = assign_sandhangan_aware(
        B_desk, labels, comps, peaks, core_bands, valleys, h_m,
        enable_split=True,
    )

    # Save diagnostic figure (4 rows: Original+Cuts, Binary+HPP, Centroid CC, Sandhangan-Aware CC)
    fig = plt.figure(figsize=(15, 11), dpi=130)
    gs = fig.add_gridspec(3, 2, width_ratios=[4.2, 1.0], wspace=0.06, hspace=0.22)

    # Row 0 Left: Deskewed original + Naive HPP cut lines (red dashed) & peaks (cyan dotted)
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.imshow(cv2.cvtColor(img_desk, cv2.COLOR_BGR2RGB))
    for v in valleys:
        ax0.axhline(v, color="red", linestyle="--", linewidth=1.1, alpha=0.9)
    for p in peaks:
        ax0.axhline(p, color="cyan", linestyle=":", linewidth=0.8, alpha=0.7)
    ax0.set_title(
        f"{name} ({media}) | GT={gt_lines}, Det={K} | skew={skew_deg:+.2f}° | h_m={h_m:.1f}px | "
        f"Naive sliced CCs={base1['sliced_ccs']}/{len(comps)}",
        fontsize=10,
    )
    ax0.axis("off")

    # Row 0 Right: Raw vs Core-Filtered HPP
    ax0r = fig.add_subplot(gs[0, 1], sharey=ax0)
    ys = np.arange(B_desk.shape[0])
    ax0r.plot(loc["raw_hpp"], ys, color="gray", alpha=0.45, linewidth=0.8, label="Raw HPP")
    ax0r.plot(loc["H_smooth"], ys, color="navy", linewidth=1.2, label="Core Smoothed")
    for p in peaks:
        ax0r.plot(loc["H_smooth"][p], p, "ro", markersize=4)
    for v in valleys:
        ax0r.axhline(v, color="red", linestyle="--", linewidth=0.7, alpha=0.6)
    ax0r.set_title("HPP (Raw vs Core)", fontsize=9)
    ax0r.tick_params(labelsize=7)
    ax0r.legend(fontsize=7, loc="lower right")

    # Row 1 Left: Binarized foreground mask B*
    ax1 = fig.add_subplot(gs[1, 0])
    ax1.imshow(B_desk, cmap="gray")
    for (yt, yb) in core_bands:
        ax1.axhspan(yt, yb, color="lime", alpha=0.14)
    ax1.set_title(
        f"Stage 1-3: Binarized B* + Detected Core Bands (green) | Total CCs={len(comps)}",
        fontsize=10,
    )
    ax1.axis("off")

    # Row 1 Right: Summary stats text box
    ax1r = fig.add_subplot(gs[1, 1])
    ax1r.axis("off")
    stats_txt = (
        f"Resolution: {img.shape[1]}x{img.shape[0]}\n"
        f"GT lines: {gt_lines}\n"
        f"Detected: {K}\n"
        f"Skew: {skew_deg:+.2f}°\n"
        f"Est. h_m: {h_m:.1f} px\n"
        f"Est. dy: {loc['dy_est']:.1f} px\n\n"
        f"Anchors: {prop['n_anchors']}\n"
        f"Floating: {prop['n_floating']}\n"
        f"2A Splits: {prop['n_splits']}\n"
        f"Diff vs Centroid:\n"
        f"  {prop['reassigned_diff_from_centroid']} CCs\n"
        f"Naive Sliced:\n"
        f"  {base1['sliced_ccs']} CCs"
    )
    ax1r.text(0.05, 0.95, stats_txt, va="top", family="monospace", fontsize=8.5)

    # Row 2 Left: Proposed Sandhangan-Aware CC overlay (colored by line + yellow boxes on 2A splits)
    ax2 = fig.add_subplot(gs[2, 0])
    overlay = colorize_line_map(img_desk, prop["line_map"], alpha=0.72)
    ax2.imshow(overlay)
    for (x1, x2, y_sp, _) in prop["split_events"]:
        ax2.plot([x1, x2], [y_sp, y_sp], color="yellow", linewidth=2.0)
    ax2.set_title(
        f"Stage 4: Proposed Sandhangan-Aware CC Reassignment "
        f"(2A splits={prop['n_splits']}, diff vs centroid={prop['reassigned_diff_from_centroid']})",
        fontsize=10,
    )
    ax2.axis("off")

    # Row 2 Right: Highlight CCs where Proposed != Centroid Baseline
    ax2r = fig.add_subplot(gs[2, 1])
    diff_mask = (prop["line_map"] > 0) & (base2["line_map"] > 0) & (prop["line_map"] != base2["line_map"])
    vis_diff = np.zeros((*B_desk.shape, 3), dtype=np.uint8)
    vis_diff[B_desk] = [180, 180, 180]
    vis_diff[diff_mask] = [255, 40, 40]
    ax2r.imshow(vis_diff, aspect="auto")
    ax2r.set_title("Reassigned vs\nCentroid (red)", fontsize=8.5)
    ax2r.axis("off")

    fig_path = out_dir / f"{name}_diagnostic.png"
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)

    # Export masked line strips
    lines_dir = out_dir / "lines" / name
    lines_dir.mkdir(parents=True, exist_ok=True)
    strips = extract_masked_lines(img_desk, prop["line_map"], K)
    for idx, st in enumerate(strips, start=1):
        cv2.imwrite(str(lines_dir / f"line_{idx:02d}.png"), st)

    return {
        "name": name,
        "media": media,
        "gt_lines": gt_lines,
        "det_lines": K,
        "skew_deg": round(skew_deg, 2),
        "h_m": round(h_m, 1),
        "dy_est": round(loc["dy_est"], 1),
        "total_ccs": len(comps),
        "naive_sliced_ccs": base1["sliced_ccs"],
        "anchors": prop["n_anchors"],
        "floating": prop["n_floating"],
        "splits_2a": prop["n_splits"],
        "diff_vs_centroid": prop["reassigned_diff_from_centroid"],
    }


def main():
    out_dir = Path("outputs/diagnostics")
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    print(
        f"{'Name':<12} {'Media':<10} {'GT':>3} {'Det':>3} {'Skew':>6} {'h_m':>5} "
        f"{'CCs':>5} {'Sliced':>6} {'Anch':>5} {'Float':>5} {'Split':>5} {'DiffC':>5}"
    )
    print("-" * 82)
    for name, media, path, gt in DATASET:
        res = run_single(name, media, path, gt, out_dir)
        results.append(res)
        print(
            f"{res['name']:<12} {res['media']:<10} {res['gt_lines']:>3} {res['det_lines']:>3} "
            f"{res['skew_deg']:>+6.2f} {res['h_m']:>5.1f} {res['total_ccs']:>5} "
            f"{res['naive_sliced_ccs']:>6} {res['anchors']:>5} {res['floating']:>5} "
            f"{res['splits_2a']:>5} {res['diff_vs_centroid']:>5}"
        )

    with open(out_dir / "summary.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
