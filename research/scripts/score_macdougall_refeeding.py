"""Read the independent C-terminal MYC blot and four parental qPCR charts in the Toronto thesis."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LABELS = ["growing", "starved", "0.5", "1", "2", "4", "8", "12", "16", "24"]
LANES = [236, 276, 313, 352, 390, 428, 467, 506, 547, 586]


def band_signal(image, x, y, halfwidth, band_radius, background):
    """Subtract the mean of symmetric flanks, allowing a local linear background slope."""
    left, right = x-halfwidth, x+halfwidth+1
    inside = image[y-band_radius:y+band_radius+1, left:right]
    lo, hi = background
    flanks = np.concatenate([image[y-hi:y-lo+1, left:right], image[y+lo:y+hi+1, left:right]])
    return dict(mean_band_contrast=float(flanks.mean()-inside.mean()), band_mean=float(inside.mean()),
                background_mean=float(flanks.mean()), near_black_fraction=float((inside <= 5).mean()))


def bar_height(image, x, y_start, zero_y, upper_y, upper_value):
    """Read the filled bar outside its central error line and cap."""
    heights = []
    for offset in (-7,-6,-5,5,6,7):
        ink = np.flatnonzero(image[y_start:zero_y+1, x+offset] < 40)
        # Skip the thin error-bar cap and accept only a vertical run of bar ink.
        runs = np.split(ink, np.where(np.diff(ink) != 1)[0]+1)
        bar = next(r for r in reversed(runs) if len(r) and r[-1] + y_start >= zero_y-1)
        heights.append((zero_y-y_start-bar[0]) * upper_value/(zero_y-upper_y))
    return float(median(heights))


def quantify(image_path):
    from PIL import Image

    image_sha = hashlib.sha256(image_path.read_bytes()).hexdigest()
    if image_sha != "fb7cfa5c02ca8693c1543897c50d058fefa449a773bdf9239bd8a3d79143ce4b":
        raise ValueError("Expected the lossless Figure 3 raster extracted from Toronto PDF page 28")
    image = np.asarray(Image.open(image_path).convert("L"), dtype=float)
    if image.shape != (897, 743):
        raise ValueError("Unexpected original figure dimensions")
    # The MYC and actin bands tilt slightly across the gel. Positions follow the band centers.
    myc_y = [81,80,82,83,84,85,85,86,85,84]
    actin_y = [290,288,290,291,291,293,294,295,296,296]
    blot = {}
    for width in (6,9,12):
        for flanks in ((8,11),(10,13),(12,15)):
            samples = {}
            for name, x, my, ac in zip(LABELS, LANES, myc_y, actin_y):
                myc = band_signal(image,x,my,width,5,flanks)
                actin = band_signal(image,x,ac,width,3,(7,10))
                samples[name] = dict(MYC=myc,actin=actin,MYC_per_actin=myc["mean_band_contrast"] / actin["mean_band_contrast"])
            reference = samples["starved"]["MYC_per_actin"]
            for sample in samples.values():
                sample["fold_vs_starved"] = sample["MYC_per_actin"]/reference if reference > 0 else None
            blot[f"{width}_{flanks[0]}-{flanks[1]}"] = samples
    panels = {
        "MYC": ([139,195,252,308,365], 360,548,360,8),
        "CCND2": ([478,532,587,642,695], 371,550,371,5),
        "CDKN1A": ([145,200,255,311,367], 630,815,630,1.5),
        "CCNB1": ([480,533,588,642,696], 638,818,638,40)}
    rna = {g:{name:bar_height(image,x,y_start,zero,upper,maximum) for x,name in zip(xs,("growing","starved","8","16","24"))}
           for g,(xs,y_start,zero,upper,maximum) in panels.items()}
    grade = json.loads(gzip.decompress((ROOT/"results/macdougall_refeeding_forecast_tight.json.gz").read_bytes()))
    predicted = grade["folds_vs_own_starved_sample"]["24"]
    scores = {}
    for gene, measured in rna.items():
        # The authors' qPCR unit is normalized to the starved sample; graphic rounding affects its exact height.
        obs = np.log2([measured[str(t)] for t in (8,16,24)])
        fit = np.log2([predicted[gene][t] for t in (8,16,24)])
        scores[gene] = {"constant_MAE":float(np.mean(abs(obs))),"model_MAE":float(np.mean(abs(obs-fit)))}
    return dict(figure_sha256=image_sha,blot=blot,primary_geometry="9_10-13",qpcr=rna,qpcr_log2_error=scores,
                source_pdf_sha256="d59ebd5c785f52a7024ff724b16675003b3e4ab0cdf630aa69d0ae3f6d82d5cb",
                source_pdf_url="https://utoronto.scholaris.ca/server/api/core/bitstreams/c6a6915e-b2a5-46e8-b483-4b39c41e2bbb/content")


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("image",type=Path)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    args.output.write_bytes(gzip.compress(json.dumps(quantify(args.image), sort_keys=True,allow_nan=False).encode(),mtime=0))
