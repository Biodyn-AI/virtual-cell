"""Score the prespecified cyclin A × CDK4/6 interaction on parental MCF10A 4C exit."""

import argparse
from pathlib import Path

import numpy as np

from lineage_clock import save
from rb_independent_division import digest

HASHES = {
    "Non-targeting_CDK4_6i": "8dfed63489ae9302ce18353dedf49ce50f4ab9afe618c94fc1adcdec97a23448",
    "Non-targeting_Vehicle": "53d658ca396047414d7f643308ba777780ce5f93a1fcadf063bb33ba354aa487",
    "siCyclinA_CDK4_6i": "c784d9b568209d96026d32c9ba003aa16ce37844e27cdf7b2c5cb04acbcf72a3",
    "siCyclinA_Vehicle": "8d996c5dbb4b9a53e9ad1c2daa00df3f257afde13ed646f7653dc5436ced58a3",
}


def otsu(values):
    counts, edges = np.histogram(values, bins=256)
    centers = (edges[1:] + edges[:-1]) / 2
    w = np.cumsum(counts) / sum(counts)
    first = np.cumsum(counts * centers) / sum(counts)
    variance = np.full_like(first, -np.inf)
    np.divide(
        (first[-1] * w - first) ** 2, w * (1 - w), out=variance, where=(w > 0) & (w < 1)
    )
    return float(edges[np.argmax(variance) + 1])


def analyze(samples):
    ctrl = samples["Non-targeting_Vehicle"]
    dna = np.log2(ctrl[:, 0])
    split = otsu(dna)
    center = float(np.median(dna[dna <= split]) + 1.0)
    scale = float(np.median(np.abs(ctrl[:, 1])))
    threshold = float(np.sinh(otsu(np.arcsinh(ctrl[:, 1] / scale))) * scale)
    widths = {}
    for width in (0.2, 0.25, 0.3):
        arms = {}
        for arm, m in samples.items():
            cells = m[np.abs(np.log2(m[:, 0]) - center) <= width, 1]
            arms[arm] = {
                "total": len(m),
                "4C": len(cells),
                "low_geminin": float(np.mean(cells <= threshold)),
                "median_geminin": float(np.median(cells)),
            }
        contrast = {
            character: float(
                (
                    arms["siCyclinA_CDK4_6i"][character]
                    - arms["siCyclinA_Vehicle"][character]
                )
                - (
                    arms["Non-targeting_CDK4_6i"][character]
                    - arms["Non-targeting_Vehicle"][character]
                )
            )
            for character in ("low_geminin", "median_geminin")
        }
        widths[str(width)] = {"arms": arms, "interaction": contrast}
    return {
        "center_4C_log2": center,
        "geminin_cut": threshold,
        "widths": widths,
        "source_sha256": HASHES,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    samples = {}
    for arm, expected in HASHES.items():
        f = args.raw / f"MCF10a_{arm}_DAPI_Geminin.csv"
        if digest(f) != expected:
            raise ValueError(f"Changed parental assay in {arm}")
        x = np.loadtxt(f, delimiter=",")
        if (
            x.ndim != 2
            or x.shape[1] != 2
            or not np.isfinite(x).all()
            or np.any(x[:, 0] <= 0)
        ):
            raise ValueError("Invalid paired DNA and geminin inputs")
        samples[arm] = x
    save(args.output, analyze(samples))
