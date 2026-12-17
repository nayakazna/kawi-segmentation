"""
Generate Set B figures for Section IV (Results and Discussion):
  1. docs/figures/sec4_full_plates.png (full-width):
       Laguna (10-line copper) + Kwak I (17-line estampage) final colored segmentation.
  2. docs/figures/sec4_strips_compare.png (full-width):
       Naive HPP valley cut vs Proposed masked strip on Pabuharan (copper) & Maribong (estampage).
  3. docs/figures/sec4_centroid_vs_proposed_col.png (single-column stacked):
       Baseline 2 (Centroid CC) vs Proposed (+ 2A split) on Maribong lines 2-4.
  4. docs/figures/sec4_clahe_vs_blackhat.png (single-column stacked):
       CLAHE + Sauvola vs Black-Hat + Sauvola on a patinated crop of Sobhamrta (copper).
"""

from pathlib import Path
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import uniform_filter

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

PALETTE = np.array([
    [220, 45, 70],    # red
    [40, 165, 75],    # green
    [20, 115, 205],   # blue
    [235, 130, 35],   # orange
    [145, 45, 175],   # purple
    [20, 170, 175],   # teal
    [220, 50, 180],   # magenta
    [130, 175, 30],   # olive
], dtype=np.uint8)


def colorize(img_bgr: np.ndarray, line_map: np.ndarray, alpha: float = 0.72) -> np.ndarray:
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    out = rgb.copy()
    fg = line_map > 0
    if np.any(fg):
        cols = PALETTE[(line_map[fg] - 1) % len(PALETTE)].astype(np.float32)
        out[fg] = (1.0 - alpha) * rgb[fg] + alpha * cols
    return np.clip(out, 0, 255).astype(np.uint8)


def run_pipeline(media: str, path: str) -> dict:
    img_raw = cv2.imread(path)
    img = resize_to_max_width(img_raw, max_width=1800)

    erode_px = max(12, int(round(0.022 * min(img.shape[:2]))))
    I0, roi = extract_channel_and_roi(img, media=media, erode_px=erode_px)
    B, _ = preprocess_and_binarize(
        I0, roi,
        blackhat_radius=12,
        blur_sigma=0.8,
        sauvola_window=45,
        sauvola_k=0.25,
        min_area=12,
    )
    skew = estimate_skew_hpp(B, max_angle=5.0)
    B_desk = rotate_image(B.astype(np.uint8), skew, border_val=0) > 0
    img_desk = rotate_image(img, skew, border_val=(0, 0, 0))

    labels, comps = extract_components(B_desk)
    h_m = estimate_base_height(comps, B_desk.shape[0], B_desk.shape[1])
    loc = localize_core_lines(B_desk, labels, comps, h_m)

    base1 = assign_baseline_naive_hpp(B_desk, comps, loc["valleys"])
    base2 = assign_baseline_centroid_cc(labels, comps, loc["peaks"])
    prop = assign_sandhangan_aware(
        B_desk, labels, comps, loc["peaks"], loc["core_bands"], loc["valleys"], h_m,
        enable_split=True,
    )
    strips = extract_masked_lines(img_desk, prop["line_map"], len(loc["peaks"]))
    return {
        "img": img,
        "I0": I0,
        "roi": roi,
        "B": B,
        "img_desk": img_desk,
        "B_desk": B_desk,
        "loc": loc,
        "base1": base1,
        "base2": base2,
        "prop": prop,
        "strips": strips,
    }


def make_full_plates(lag_res: dict, kwak_res: dict, out_path: Path):
    """Full-plate final colored segmentation on Laguna (10-line copper) + Kwak I (17-line estampage)."""
    ov_lag = colorize(lag_res["img_desk"], lag_res["prop"]["line_map"], alpha=0.70)
    ov_kwak = colorize(kwak_res["img_desk"], kwak_res["prop"]["line_map"], alpha=0.70)

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.55), dpi=220)
    for ax, ov, res, title in [
        (axes[0], ov_lag, lag_res, "(a) Laguna (Copper, 10/10 lines)"),
        (axes[1], ov_kwak, kwak_res, "(b) Kwak I (Estampage, 17/17 lines)"),
    ]:
        ax.imshow(ov)
        h, w = ov.shape[:2]
        ax.set_xlim(0, w - 1)
        ax.set_ylim(h - 1, 0)
        for (x1, x2, y_sp, _) in res["prop"]["split_events"]:
            ax.plot([x1, x2], [y_sp, y_sp], color="yellow", linewidth=1.2)
        ax.set_title(title, fontsize=8, pad=3)
        ax.axis("off")

    plt.tight_layout(pad=0.25, w_pad=0.45)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_strip_comparison(pab_res: dict, mar_res: dict, out_path: Path):
    """Compare Naive HPP valley slice vs Proposed masked strip on Copper & Estampage."""
    b1_p = pab_res["base1"]["bounds"]
    pab_naive = pab_res["img_desk"][b1_p[1]:b1_p[2], 320:1480]
    pab_prop_full = pab_res["strips"][1]
    _, xs_p = np.where(pab_res["prop"]["line_map"] == 2)
    x0_p = max(0, int(xs_p.min()) - 8)
    pab_prop = pab_prop_full[:, max(0, 320 - x0_p):max(0, 1480 - x0_p)]

    b1_m = mar_res["base1"]["bounds"]
    mar_naive = mar_res["img_desk"][b1_m[2]:b1_m[3], 640:1760]
    mar_prop_full = mar_res["strips"][2]
    _, xs_m = np.where(mar_res["prop"]["line_map"] == 3)
    x0_m = max(0, int(xs_m.min()) - 8)
    mar_prop = mar_prop_full[:, max(0, 640 - x0_m):max(0, 1760 - x0_m)]

    fig, axes = plt.subplots(4, 1, figsize=(7.2, 3.85), dpi=220)
    panels = [
        (pab_naive, "(a) Pabuharan Line 2 (Copper): Naive HPP Valley Cut"),
        (pab_prop,  "(b) Pabuharan Line 2 (Copper): Proposed Sandhangan-Aware Strip"),
        (mar_naive, "(c) Maribong Line 3 (Estampage): Naive HPP Valley Cut"),
        (mar_prop,  "(d) Maribong Line 3 (Estampage): Proposed Sandhangan-Aware Strip"),
    ]
    for ax, (im, title) in zip(axes, panels):
        ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        ax.set_title(title, fontsize=7.5, loc="left", pad=2.0)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#888888")
            sp.set_linewidth(0.6)

    plt.tight_layout(pad=0.30, h_pad=0.45)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_centroid_vs_proposed_col(mar_res: dict, out_path: Path):
    """Single-column stacked zoom of Baseline 2 (Centroid CC) vs Proposed (+ 2A Split) on Maribong."""
    img_desk = mar_res["img_desk"]
    ov_base2 = colorize(img_desk, mar_res["base2"]["line_map"], alpha=0.72)
    ov_prop = colorize(img_desk, mar_res["prop"]["line_map"], alpha=0.72)

    y1, y2 = 120, 395
    x1, x2 = 860, 1660

    diff_mask = (
        (mar_res["prop"]["line_map"] > 0)
        & (mar_res["base2"]["line_map"] > 0)
        & (mar_res["prop"]["line_map"] != mar_res["base2"]["line_map"])
    )[y1:y2, x1:x2]

    fig, axes = plt.subplots(2, 1, figsize=(3.55, 2.75), dpi=220)
    axes[0].imshow(ov_base2[y1:y2, x1:x2])
    axes[0].set_xlim(0, x2 - x1 - 1)
    axes[0].set_ylim(y2 - y1 - 1, 0)
    axes[0].set_title("(a) Baseline 2: Nearest-Centroid CC", fontsize=7.5, loc="left", pad=2)
    axes[0].axis("off")

    axes[1].imshow(ov_prop[y1:y2, x1:x2])
    axes[1].set_xlim(0, x2 - x1 - 1)
    axes[1].set_ylim(y2 - y1 - 1, 0)
    for (sx1, sx2, sy, _) in mar_res["prop"]["split_events"]:
        if y1 <= sy <= y2 and sx2 >= x1 and sx1 <= x2:
            axes[1].plot(
                [max(0, sx1 - x1), min(x2 - x1 - 1, sx2 - x1)],
                [sy - y1, sy - y1],
                color="yellow", linewidth=1.6,
            )
    axes[1].set_title("(b) Proposed: Sandhangan-Aware CC + 2A Split", fontsize=7.5, loc="left", pad=2)
    axes[1].axis("off")

    num, _, stats, _ = cv2.connectedComponentsWithStats(diff_mask.astype(np.uint8), connectivity=8)
    if num > 1:
        order = 1 + np.argsort(stats[1:, cv2.CC_STAT_AREA])[::-1]
        for idx in order[:4]:
            if stats[idx, cv2.CC_STAT_AREA] < 35:
                continue
            bx = stats[idx, cv2.CC_STAT_LEFT] - 4
            by = stats[idx, cv2.CC_STAT_TOP] - 4
            bw = stats[idx, cv2.CC_STAT_WIDTH] + 8
            bh = stats[idx, cv2.CC_STAT_HEIGHT] + 8
            for ax in axes:
                rect = plt.Rectangle((bx, by), bw, bh, fill=False, edgecolor="white", linewidth=1.05, linestyle="--")
                ax.add_patch(rect)

    plt.tight_layout(pad=0.25, h_pad=0.45)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_clahe_vs_blackhat(pab_res: dict, out_path: Path):
    """Single-column ablation comparing CLAHE + Sauvola vs Black-Hat + Sauvola on Pabuharan copper patina."""
    I0 = pab_res["I0"]
    roi = pab_res["roi"]
    B_bh = pab_res["B"]

    # Reproduce CLAHE + Sauvola on the exact same I0 & roi
    I_filled = I0.copy()
    I_filled[~roi] = float(np.median(I0[roi]))
    I_smooth = cv2.GaussianBlur(I_filled, (0, 0), sigmaX=0.8)
    u8 = np.clip(I_smooth * 255.0, 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(16, 8))
    I_clahe = clahe.apply(u8).astype(np.float64) / 255.0
    I_clahe[~roi] = 1.0
    mean = uniform_filter(I_clahe, size=51, mode="reflect")
    mean_sq = uniform_filter(I_clahe * I_clahe, size=51, mode="reflect")
    std = np.sqrt(np.maximum(mean_sq - mean * mean, 0.0))
    R_dyn = max(float(np.percentile(std[roi], 99.0)), 1e-5)
    B_clahe = (I_clahe < mean * (1.0 + 0.12 * (std / R_dyn - 1.0))) & roi

    # Crop central-left patina region across lines 1-4 (y=60..390, x=120..1080)
    y1, y2, x1, x2 = 70, 380, 140, 1120

    fig, axes = plt.subplots(2, 1, figsize=(3.55, 2.55), dpi=220)
    axes[0].imshow(B_clahe[y1:y2, x1:x2], cmap="gray")
    axes[0].set_title("(a) CLAHE + Sauvola (patina blobs merge lines)", fontsize=7.5, loc="left", pad=2)
    axes[0].set_xticks([]); axes[0].set_yticks([])

    axes[1].imshow(B_bh[y1:y2, x1:x2], cmap="gray")
    axes[1].set_title("(b) Black-Hat + Sauvola (grooves isolated cleanly)", fontsize=7.5, loc="left", pad=2)
    axes[1].set_xticks([]); axes[1].set_yticks([])

    for ax in axes:
        for sp in ax.spines.values():
            sp.set_edgecolor("#777777")
            sp.set_linewidth(0.6)

    plt.tight_layout(pad=0.25, h_pad=0.45)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main():
    fig_dir = Path("docs/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    pab = run_pipeline("copper", "data/copper/pabuharan_ind_ch_57.png")
    lag = run_pipeline("copper", "data/copper/laguna_cg2022-003.png")
    mar = run_pipeline("estampage", "data/estampage/maribong_kern_e55.jpg")
    kwak = run_pipeline("estampage", "data/estampage/kwak1_kern_e6.jpg")

    make_full_plates(lag, kwak, fig_dir / "sec4_full_plates.png")
    make_strip_comparison(pab, mar, fig_dir / "sec4_strips_compare.png")
    make_centroid_vs_proposed_col(mar, fig_dir / "sec4_centroid_vs_proposed_col.png")
    make_clahe_vs_blackhat(pab, fig_dir / "sec4_clahe_vs_blackhat.png")
    print("All 4 Set B figures generated!")


if __name__ == "__main__":
    main()
