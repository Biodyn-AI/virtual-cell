"""Read the published MYC intensity distributions and loading-control bands at 24 h."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


SOURCE_HASHES = {
    "worster-fig1.jpg": "4b465b1d05b53bc74bb0869d773d4c82b0ee0c9b8a09bde5dae1a5949b211ae5",
    "yerbes-fig6.jpg": "d16ba3c510365c2fcc2f9facde41232395106cdca93a6757f228c00708ed1c38",
}


def color_peaks(region, dark_cutoff, separation):
    """Locate each trace near its unit-frequency maximum inside the panel frame."""
    red, green, blue = region.transpose(2, 0, 1).astype(int)
    maximum = region.max(axis=2).astype(int)
    neutral = maximum - region.min(axis=2) < 20
    masks = {
        "no_GF": neutral & (maximum < dark_cutoff),
        "IGF1": green - np.maximum(red, blue) > separation,
        "EGF": blue - np.maximum(red, green) > separation,
    }
    peaks = {}
    for arm, mask in masks.items():
        columns = np.where(mask.any(axis=0))[0]
        if not columns.size:
            raise ValueError(f"Missing {arm} trace near its peak")
        peaks[arm] = float(np.median(columns))
    return peaks


def modal_fold(peaks, pixels_per_decade):
    return 10 ** ((peaks["EGF"] - peaks["no_GF"]) / pixels_per_decade)


def worster_modes(image):
    # Decade ticks 100, 1000 and 10000 are at x = 412, 466 and 520.
    # The top border is y = 282. Equal modal frequency is one in all conditions.
    runs = []
    for strip_height in [2, 4, 6]:
        region = image[283:283 + strip_height, 414:518]
        for cutoff, separation in [(90, 55), (120, 45), (150, 35)]:
            peaks = color_peaks(region, cutoff, separation)
            positions = {arm: 414 + x for arm, x in peaks.items()}
            runs.append({
                "roi_height": strip_height, "neutral_max": cutoff, "color_gap": separation,
                "peak_x": positions, "EGF_over_no_GF_mode": modal_fold(positions, 54),
                "peak_arbitrary_intensity": {
                    arm: 100 * 10 ** ((x - 412) / 54) for arm, x in positions.items()
                },
            })
    return {"panel": "1C", "pixels_per_decade": 54, "x_at_100": 412,
            "primary": runs[4], "extraction_sensitivity": runs}


def band_signal(image, xrange, yrange, background):
    band = image[slice(*yrange), slice(*xrange)].astype(float)
    reference = np.median(np.concatenate([patch.ravel() for patch in background]))
    intensity = float(np.sum(reference - band))
    if intensity <= 0:
        raise ValueError("Background-adjusted band density must be positive")
    return intensity


def interlane_gaps(image, yrange, windows):
    """Find the brightest average column in each visually separated gap."""
    strip = image[slice(*yrange)]
    return [left + int(np.argmax(strip[:, left:right].mean(axis=0))) for left, right in windows]


def yerbes_bands(image):
    # The paired lanes have identical preincubation ('-'). Lane 2 omits EGF,
    # and lane 3 receives it. Keep the same area in both lanes for each band.
    runs = []
    for width in [13, 17, 21]:
        for method in ["lane_edge_rows", "interlane_columns"]:
            signals = {}
            gap_positions = {}
            for band, (y0, y1), edge_rows in [
                ("MYC", (52, 60), [60, 61]), ("GAPDH", (123, 131), [121, 132]),
            ]:
                # GAPDH lanes shift laterally relative to MYC, so identify each
                # strip's bright interlane gaps independently of its treatment labels.
                gaps = interlane_gaps(image, (y0, y1), [(112, 121), (136, 143), (160, 168)])
                gap_positions[band] = gaps
                for i, arm in enumerate(["no_EGF", "EGF"]):
                    x = (gaps[i] + gaps[i + 1]) // 2
                    x0, x1 = x - width // 2, x + width // 2 + 1
                    if method == "lane_edge_rows":
                        background = [image[y, x0:x1] for y in edge_rows]
                    else:
                        background = [image[y0:y1, gaps[i]], image[y0:y1, gaps[i + 1]]]
                    signals.setdefault(arm, {})[band] = band_signal(image, (x0, x1), (y0, y1), background)
            myc_fold = signals["EGF"]["MYC"] / signals["no_EGF"]["MYC"]
            loading_fold = signals["EGF"]["GAPDH"] / signals["no_EGF"]["GAPDH"]
            runs.append({"width": width, "background": method, "signals": signals,
                         "interlane_centers": gap_positions,
                         "MYC_display_fold": myc_fold, "GAPDH_display_fold": loading_fold,
                         "MYC_over_GAPDH_display_fold": myc_fold / loading_fold})
    return {"panel": "6A", "comparison_lanes": [3, 2],
            "primary": runs[2], "extraction_sensitivity": runs}


def main():
    from PIL import Image

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    assays = {"source_sha256": SOURCE_HASHES}
    for name, input_name, mode, analyze in [
        ("Worster", "worster-fig1.jpg", "RGB", worster_modes),
        ("Yerbes", "yerbes-fig6.jpg", "L", yerbes_bands),
    ]:
        path = args.source_root / input_name
        if hashlib.sha256(path.read_bytes()).hexdigest() != SOURCE_HASHES[input_name]:
            raise ValueError(f"Unexpected image digest for {name}")
        with Image.open(path) as figure:
            assays[name] = analyze(np.asarray(figure.convert(mode)))
    args.output.write_text(json.dumps(assays, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
