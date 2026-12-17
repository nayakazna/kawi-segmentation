"""
Generate real dataset assets for Section II figures:
  1. docs/figures/kawi_3zone_crop.png: High-resolution 2-line crop from Maribong (KERN E55)
     clearly showing upper sandhangan, core aksara, and lower pasangan/suku encroaching
     into the inter-line valley.
  2. docs/figures/hpp_real.dat: Real Raw HPP vs Core-Filtered Smoothed HPP values
     from Maribong (KERN E55) for native TikZ/pgfplots vector rendering.
  3. docs/figures/hpp_meta.json: Exact peaks, valleys, and core-band coordinates.
"""

import json
from pathlib import Path
import cv2
import numpy as np

from segment import (
    estimate_base_height,
    estimate_skew_hpp,
    extract_channel_and_roi,
    extract_components,
    localize_core_lines,
    preprocess_and_binarize,
    resize_to_max_width,
    rotate_image,
)


def main():
    fig_dir = Path("docs/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Use Maribong (KERN E55) for ultra-crisp 3-zone crop and 6-line HPP comparison
    img_raw = cv2.imread("data/estampage/maribong_kern_e55.jpg")
    img = resize_to_max_width(img_raw, max_width=1800)

    erode_px = max(12, int(round(0.022 * min(img.shape[:2]))))
    I0, roi = extract_channel_and_roi(img, media="estampage", erode_px=erode_px)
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
    img_desk = rotate_image(img, skew, border_val=(240, 235, 225))

    labels, comps = extract_components(B_desk)
    h_m = estimate_base_height(comps, B_desk.shape[0], B_desk.shape[1])
    loc = localize_core_lines(B_desk, labels, comps, h_m)

    # 1. Save a crisp 2-line crop from lines 3-4 of Maribong (around right-center with rich wulu/repha/pasangan)
    # Also save a crop from Pabuharan lines 2-3 to inspect and choose the clearest one
    p2, p3 = loc["peaks"][2], loc["peaks"][3]
    y1 = max(0, p2 - 58)
    y2 = min(img_desk.shape[0], p3 + 58)
    x1, x2 = 820, 1540
    crop_maribong = img_desk[y1:y2, x1:x2]
    cv2.imwrite(str(fig_dir / "kawi_3zone_crop.png"), crop_maribong)

    # Compute normalized coordinates (0..1) of core bands & valley inside this crop for exact TikZ overlay
    crop_h = y2 - y1
    b2_top, b2_bot = loc["core_bands"][2]
    b3_top, b3_bot = loc["core_bands"][3]
    val23 = loc["valleys"][2]
    crop_meta = {
        "crop_shape": [int(crop_maribong.shape[1]), int(crop_maribong.shape[0])],
        "line1_band_norm_from_bottom": [
            round(1.0 - (b2_bot - y1) / crop_h, 4),
            round(1.0 - (b2_top - y1) / crop_h, 4),
        ],
        "line2_band_norm_from_bottom": [
            round(1.0 - (b3_bot - y1) / crop_h, 4),
            round(1.0 - (b3_top - y1) / crop_h, 4),
        ],
        "valley_norm_from_bottom": round(1.0 - (val23 - y1) / crop_h, 4),
    }

    # 1b. Save a full-height (y=0..H) horizontal snippet of deskewed Maribong aligned 1:1 with hpp_real.dat
    # Take a crisp 700px-wide central snippet so the 6 lines are large and clear beside the HPP plot
    strip_maribong = img_desk[:, 550:1250]
    cv2.imwrite(str(fig_dir / "maribong_hpp_strip.png"), strip_maribong)

    # 2. Export real HPP curves (Raw HPP vs Core-Filtered Smoothed HPP) for pgfplots
    raw_hpp = loc["raw_hpp"]
    core_smooth = loc["H_smooth"]
    # Normalize both to [0, 1] relative to max of raw_hpp so relative energy reduction in valleys is honest
    raw_max = float(raw_hpp.max())
    core_max = float(core_smooth.max())

    dat_path = fig_dir / "hpp_real.dat"
    with open(dat_path, "w") as f:
        f.write("y raw_norm core_norm raw_px core_px\n")
        for y in range(0, len(raw_hpp), 2):
            f.write(
                f"{y} {raw_hpp[y] / raw_max:.4f} {core_smooth[y] / core_max:.4f} "
                f"{raw_hpp[y]:.1f} {core_smooth[y]:.1f}\n"
            )

    hpp_meta = {
        "image": "maribong_kern_e55.jpg",
        "height": int(B_desk.shape[0]),
        "width": int(B_desk.shape[1]),
        "h_m": round(h_m, 1),
        "peaks": loc["peaks"],
        "peak_core_norm": [round(float(core_smooth[p] / core_max), 4) for p in loc["peaks"]],
        "valleys": loc["valleys"],
        "valley_raw_norm": [round(float(raw_hpp[v] / raw_max), 4) for v in loc["valleys"]],
        "valley_core_norm": [round(float(core_smooth[v] / core_max), 4) for v in loc["valleys"]],
        "crop_meta": crop_meta,
    }
    with open(fig_dir / "hpp_meta.json", "w") as f:
        json.dump(hpp_meta, f, indent=2)

    print(json.dumps(hpp_meta, indent=2))


if __name__ == "__main__":
    main()
