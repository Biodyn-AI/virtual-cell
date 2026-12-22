"""Measure occupied brightfield area from registered, source-hashed early microscopy views."""

import argparse
import hashlib
import json
import zlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

PUBLIC = ("cyto3_30", "cyto3_45", "livecell_cp3_30", "livecell_cp3_45")
TEXTURE = ("texture_2", "texture_4", "texture_6")


def early_plane(metadata):
    row = json.loads(metadata.read_text())
    if row["hour"] not in (0, 12, 24) or row["channel"] != "brightfield":
        raise ValueError("The image must be an issued early brightfield measurement")
    (frame,) = row["clocks"]
    raw = zlib.decompress(metadata.with_suffix(".zlib").read_bytes())
    if hashlib.sha256(raw).hexdigest() != frame["sha256"]:
        raise ValueError("Different source raw pixels")
    return np.frombuffer(raw, np.uint8).reshape((frame["height"], frame["width"]))


def texture(image):
    raw = image.astype(float)
    smooth = ndi.gaussian_filter(raw, 9)
    residual = raw - smooth
    var = (
        ndi.uniform_filter(residual * residual, 7)
        - ndi.uniform_filter(residual, 7) ** 2
    )
    return np.sqrt(np.maximum(0, var))


def geometry(image, multiple):
    strength = texture(image)
    mid = np.median(strength)
    mad = np.median(np.abs(strength - mid))
    active = strength > mid + multiple * max(0.15, 1.4826 * mad)
    y, x = np.ogrid[-2:3, -2:3]
    active = ndi.binary_closing(active, structure=x * x + y * y <= 4)
    return ndi.binary_fill_holes(active)


def point_sample(image, label, n=8, margin=28):
    strength = texture(image)[margin:-margin, margin:-margin]
    if min(strength.shape) < 5:
        raise ValueError("Insufficient interior to label")
    rng = np.random.default_rng(
        int.from_bytes(hashlib.sha256(label.encode()).digest()[:8], "big")
    )
    # Randomly order ties while preserving the original scalar measurement and the exact population shares.
    order = np.lexsort((rng.random(strength.size), strength.ravel()))
    groups = np.split(order, [int(0.95 * len(order)), int(0.99 * len(order))])
    sample = []
    for idx, group in enumerate(groups):
        for chosen in rng.choice(group, n, replace=False):
            y, x = np.unravel_index(chosen, strength.shape)
            sample.append(
                {
                    "y": int(y) + margin,
                    "x": int(x) + margin,
                    "stratum": idx,
                    "weight": len(group) / len(order) / n,
                }
            )
    return sample


def quantify(actual, pred, weights):
    actual, pred, weights = map(np.asarray, (actual, pred, weights))
    keep = actual >= 0
    true = actual[keep].astype(bool)
    machine = pred[keep].astype(bool)
    w = weights[keep]
    tp = int((true & machine).sum())
    fp = int((~true & machine).sum())
    fn = int((true & ~machine).sum())
    return {
        "classifiable": int(keep.sum()),
        "uncertain": int((~keep).sum()),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": int((~true & ~machine).sum()),
        "f1": 2 * tp / max(1, 2 * tp + fp + fn),
        "visual_area": float(np.average(true, weights=w)),
        "machine_area": float(np.average(machine, weights=w)),
    }


def cards(folder, panel):
    output = folder / "area_annotations" / panel
    output.mkdir(parents=True, exist_ok=True)
    records = []
    images = {}
    for path in sorted(folder.glob(panel + "_*.json")):
        img = early_plane(path)
        # Render the whole native grayscale frame on one common within-frame intensity scale.
        lo, hi = np.percentile(img, [0.1, 99.9])
        images[path.stem] = np.uint8(
            np.clip((img.astype(float) - lo) * 255 / max(1, hi - lo), 0, 255)
        )
        for p in point_sample(img, "f43-v1-" + path.stem):
            records.append({**p, "source": path.stem})
    if len(records) != 144:
        raise ValueError("Every blindly sampled source date is required")
    records.sort(
        key=lambda r: hashlib.sha256(
            f"f43-anonymous {r['source']} {r['y']} {r['x']}".encode()
        ).digest()
    )
    width, height = 106, 119
    for page in range(6):
        sheet = Image.new("RGB", (width * 6, height * 4), "#222222")
        draw = ImageDraw.Draw(sheet)
        for pos in range(24):
            idx = 24 * page + pos
            r = records[idx]
            y, x = r["y"], r["x"]
            source = images[r["source"]]
            patch = source[y - 25 : y + 26, x - 25 : x + 26]
            tile = (
                Image.fromarray(patch)
                .resize((102, 102), Image.Resampling.NEAREST)
                .convert("RGB")
            )
            marks = ImageDraw.Draw(tile)
            c = 51
            for sign in (-1, 1):
                marks.line((c + sign * 7, c, c + sign * 13, c), fill="#00dc97")
                marks.line((c, c + sign * 7, c, c + sign * 13), fill="#00dc97")
            left = width * (pos % 6)
            top = height * (pos // 6)
            sheet.paste(tile, (left + 2, top + 1))
            draw.text((left + 3, top + 104), str(idx + 1), fill="white")
        sheet.save(output / f"page_{page+1}.png")
    (output / "sample.sealed.json").write_text(json.dumps(records, indent=2) + "\n")


def masks(folder, model_dir):
    from cellpose import models

    names = sorted(
        p
        for p in folder.glob("*.json")
        if p.stem.startswith(
            ("development_", "measurement_validation_", "independent_repeat_")
        )
    )
    target = folder / "mask"
    target.mkdir(exist_ok=True)
    for recipe in (*PUBLIC, *TEXTURE):
        method, size = recipe.rsplit("_", 1)
        size = int(size)
        model = (
            None
            if method == "texture"
            else models.CellposeModel(
                gpu=False, pretrained_model=str(model_dir / method)
            )
        )
        for path in names:
            dest = target / f"{path.stem}__{recipe}.npz"
            if dest.exists():
                continue
            img = early_plane(path)
            if model is None:
                mask = geometry(img, size)
            else:
                labels, _, _ = model.eval(
                    img, diameter=size, channels=[0, 0], normalize=True, batch_size=4
                )
                mask = labels > 0
            np.savez_compressed(dest, mask=mask)
            print(path.stem, recipe, float(mask.mean()), flush=True)


def quality(actual, pred, weights):
    actual = np.asarray(actual)
    main = quantify(actual, pred, weights)
    return {
        "primary": main,
        "ambiguous_as_background": quantify(np.maximum(actual, 0), pred, weights),
        "ambiguous_as_foreground": quantify(
            np.where(actual == -1, 1, actual), pred, weights
        ),
        "accepted": bool(
            (actual == 1).sum() >= 12
            and (actual == 0).sum() >= 12
            and main["classifiable"] >= 0.75 * len(actual)
            and main["f1"] >= 0.7
            and abs(main["visual_area"] - main["machine_area"])
            <= max(0.0075, 0.35 * main["visual_area"])
        ),
    }


def score_masks(folder, panel):
    root = folder / "area_annotations" / panel
    rows = json.loads((root / "sample.sealed.json").read_text())
    actual = np.array(json.loads((root / "observer.json").read_text())["labels"])
    weights = np.array([r["weight"] for r in rows])
    strata = np.array([r["stratum"] for r in rows])
    if len(actual) != len(rows) or not np.isin(actual, [-1, 0, 1]).all():
        raise ValueError("Invalid masked visual review")
    recipes = (*PUBLIC, *TEXTURE)
    selected = folder / "registered_reader.json"
    if panel == "development" and selected.exists():
        raise ValueError("The original development selection is already sealed")
    if panel == "measurement_validation" and not selected.exists():
        raise ValueError("Freeze the development reader first")
    outputs = {}
    for method in recipes:
        fields = {}
        predicted = []
        for r in rows:
            src = r["source"]
            if src not in fields:
                with np.load(folder / "mask" / f"{src}__{method}.npz") as pack:
                    fields[src] = pack["mask"]
            predicted.append(bool(fields[src][r["y"], r["x"]]))
        predicted = np.array(predicted)
        overall = quality(actual, predicted, weights)
        overall["by_stratum"] = {
            str(st): quantify(
                actual[strata == st], predicted[strata == st], weights[strata == st]
            )
            for st in np.unique(strata)
        }
        overall["whole_frame_area_fraction"] = {
            name: float(mask.mean()) for name, mask in fields.items()
        }
        outputs[method] = overall
    summary = {
        "panel": panel,
        "ranked": sorted(
            recipes,
            key=lambda n: (
                -outputs[n]["primary"]["f1"],
                abs(
                    outputs[n]["primary"]["machine_area"]
                    - outputs[n]["primary"]["visual_area"]
                ),
            ),
        ),
        "results": outputs,
        "observer_sha256": hashlib.sha256(
            (root / "observer.json").read_bytes()
        ).hexdigest(),
    }
    receipt = root / "scores.json"
    receipt.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    if panel == "development":
        choice = summary["ranked"][0]
        selected.write_text(
            json.dumps(
                {
                    "selected": choice,
                    "development_scores_sha256": hashlib.sha256(
                        receipt.read_bytes()
                    ).hexdigest(),
                },
                indent=2,
            )
            + "\n"
        )
    else:
        choice = json.loads(selected.read_text())["selected"]
        (folder / "measurement_acceptance.json").write_text(
            json.dumps(
                {
                    "selected": choice,
                    "accepted": outputs[choice]["accepted"],
                    "independent_reference": outputs[choice],
                    "all_receipt_sha256": hashlib.sha256(
                        receipt.read_bytes()
                    ).hexdigest(),
                },
                indent=2,
            )
            + "\n"
        )
    print(
        panel,
        choice,
        outputs[choice]["primary"]["f1"],
        outputs[choice]["accepted"],
        flush=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("action", choices=("cards", "masks", "score"))
    cli.add_argument(
        "--panel",
        choices=("development", "measurement_validation", "independent_repeat"),
    )
    cli.add_argument("--models", type=Path)
    p = cli.parse_args()
    if p.action == "cards":
        cards(p.folder, p.panel)
    elif p.action == "masks":
        masks(p.folder, p.models)
    else:
        score_masks(p.folder, p.panel)
