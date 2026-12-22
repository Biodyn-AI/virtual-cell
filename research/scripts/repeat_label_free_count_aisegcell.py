"""Issue a published brightfield nucleus segmenter on the blinded two-site JUMP panel."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from repeat_label_free_count_issue import digest, protected_json
from skimage.measure import label
from skimage.util import img_as_ubyte


def input_plane(image, rescale):
    image = np.asarray(image)
    if image.ndim != 2 or not np.isfinite(image).all():
        raise ValueError("Expected one finite grayscale plane")
    if rescale:
        lo, hi = np.percentile(image, [1, 99])
        if lo == hi:
            return np.zeros(image.shape, np.uint8)
        return img_as_ubyte(np.clip((image.astype(float) - lo) / (hi - lo), 0, 1))
    # This is the conversion in ETH's Dataset_predict.__getitem__.
    return img_as_ubyte(image)


def mask_measurements(mask):
    instances = label(mask, connectivity=2)
    areas = np.bincount(instances.ravel())[1:]
    return {
        name: {
            "count": int((areas >= limit).sum()),
            "occupied_pixels": int(areas[areas >= limit].sum()),
        }
        for name, limit in (("unfiltered", 1), ("min16", 16), ("min64", 64))
    }


def predict_image(model, image):
    import torch

    with torch.inference_mode():
        inp = torch.from_numpy(image).float()[None, None] / 255
        probability = model(inp)
        if (
            tuple(probability.shape) != (1, 1, *image.shape)
            or not torch.isfinite(probability).all()
        ):
            raise ValueError("Invalid source-sized foreground probabilities")
        return (probability[0, 0] >= 0.5).cpu().numpy()


def source_image(path):
    with np.load(path, allow_pickle=False) as rec:
        if rec.files != ["brightfield"]:
            raise ValueError("Expected only the masked brightfield channel")
        return rec["brightfield"]


def issue(jump, original, pilot):
    import torch
    from aisegcell.models.unet import LitUnet

    dest = jump / "literature/aisegcell"
    stage = dest / "measurements"
    stage.mkdir(exist_ok=True)
    sources = json.loads((dest / "sources.json").read_text())
    weight = dest / "checkpoint.ckpt"
    weight_sha = digest(weight)
    if weight_sha != sources["checkpoint.ckpt"]["sha256"]:
        raise ValueError("The published weight checkpoint changed")
    torch.set_num_threads(1)
    model = LitUnet.load_from_checkpoint(
        str(weight), map_location="cpu", weights_only=True
    ).eval()
    roster = json.loads((jump / "source_roster.json").read_text())
    if (
        digest(jump / "source_roster.json")
        != json.loads((jump / "registration.json").read_text())["source_roster_sha256"]
    ):
        raise ValueError("Registered JUMP source changed")
    refs = []
    if pilot:
        earlier = json.loads((original / "history/roster.json").read_text())
        for site in ("Munich", "Sartorius"):
            row = next(r for r in earlier if r["site"] == site)
            key = row["field"]
            refs.append(
                (
                    site + "/" + key,
                    original / "compute_inputs/images/history" / (key + ".npz"),
                    None,
                )
            )
        roster = [
            next(r for r in roster if r["role"] == "calibration" and r["site"] == site)
            for site in (5, 10)
        ]
    elif not (dest / "native_cli_agreement.json").is_file():
        raise ValueError("The original CLI comparison must finish before the full bank")
    for row in roster:
        p = jump / "physical" / row["id"]
        refs.append(
            (
                row["id"],
                p / "masked_brightfield.npz",
                json.loads((p / "projected.json").read_text())["pixels_sha256"],
            )
        )
    for key, path, expected in refs:
        out = stage / (key + ".json")
        if out.exists():
            rec = json.loads(out.read_text())
            if rec["weights_sha256"] != weight_sha or (
                expected and rec["pixels_sha256"] != expected
            ):
                raise ValueError("Existing field output differs")
            continue
        image = source_image(path)
        pixel_hash = hashlib.sha256(image.tobytes()).hexdigest()
        if expected and expected != pixel_hash:
            raise ValueError("Receiving pixels changed")
        record = {
            "field": key,
            "weights_sha256": weight_sha,
            "pixels_sha256": pixel_hash,
            "shape": image.shape,
            "images": {},
            "torch": str(torch.__version__),
        }
        for scaling in ("native", "percentile"):
            mask = predict_image(model, input_plane(image, scaling == "percentile"))
            record["images"][scaling] = {
                "mask_sha256": hashlib.sha256(mask.tobytes()).hexdigest(),
                "counts": mask_measurements(mask),
            }
            if pilot:
                out.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(out.with_suffix("." + scaling + ".npz"), mask=mask)
        out.parent.mkdir(parents=True, exist_ok=True)
        protected_json(out, record)
        print(key, record["images"]["native"]["counts"]["unfiltered"], flush=True)


def publish(jump):
    from repeat_label_free_count_jump_current import calibrated_components
    from repeat_label_free_count_jump_issue import read_inputs, write_forecasts

    root = jump / "literature/aisegcell"
    sealed = root / "seal.json"
    if sealed.exists():
        prior = json.loads(sealed.read_text())
        paths = {
            str(s): digest(root / "banks" / str(s) / "forecasts.npz") for s in (5, 10)
        }
        if (
            prior["banks"] != paths
            or prior["original_jumps"] != digest(jump / "source_roster.json")
            or prior["sources_sha256"] != digest(root / "sources.json")
            or prior["original_cli_agreement_sha256"]
            != digest(root / "native_cli_agreement.json")
        ):
            raise ValueError(
                "An existing published comparator seal differs from its dependencies"
            )
        return
    if (jump / "source_release").exists():
        raise ValueError(
            "No supplemental forecasts can be issued after physical release starts"
        )
    for site in (5, 10):
        rows = read_inputs(jump, site)
        cal = [r for r in rows if r["role"] == "calibration"]
        test = [r for r in rows if r["role"] == "held"]
        records = {}
        for row in rows:
            rec = json.loads(
                (root / "measurements" / (row["field"] + ".json")).read_text()
            )
            if (
                rec["field"] != row["field"]
                or rec["pixels_sha256"] != row["pixel_sha256"]
            ):
                raise ValueError("Optical inputs differ")
            records[row["field"]] = rec["images"]
        field = {}
        for channel in ("native", "percentile"):
            for cut in ("unfiltered", "min16", "min64"):
                a = [records[r["field"]][channel]["counts"][cut] for r in cal]
                q = [records[r["field"]][channel]["counts"][cut] for r in test]
                metrics = calibrated_components(a, [r["count"] for r in cal], q)
                field.update({f"{channel}/{cut}/{k}": v for k, v in metrics.items()})
        destination = root / "banks" / str(site)
        write_forecasts(destination, [r["field"] for r in test], field)
    if (jump / "source_release").exists():
        raise ValueError(
            "Receiving targets already released before supplementary numeric seal"
        )
    protected_json(
        root / "seal.json",
        {
            "sources_sha256": digest(root / "sources.json"),
            "original_cli_agreement_sha256": digest(root / "native_cli_agreement.json"),
            "original_jumps": digest(jump / "source_roster.json"),
            "banks": {
                str(s): digest(root / "banks" / str(s) / "forecasts.npz")
                for s in (5, 10)
            },
            "recipe": "30 fixed per laboratory; original nominations unchanged",
        },
    )


def score(jump):
    from repeat_label_free_count_jump_gate import verify_release
    from repeat_label_free_count_jump_score import exact_date_margins
    from repeat_label_free_count_score import evaluate

    primary = verify_release(jump)
    root = jump / "literature/aisegcell"
    seal = json.loads((root / "seal.json").read_text())
    original = json.loads((jump / "joint_numeric_seal.json").read_text())
    truth_path = jump / "source_release/physical_counts.json"
    truth = json.loads(truth_path.read_text())
    if truth["joint_forecast_sha256"] != primary:
        raise ValueError("Reference did not follow the original numerical seal")
    out = {}
    for site in (5, 10):
        additional = root / "banks" / str(site) / "forecasts.npz"
        if digest(additional) != seal["banks"][str(site)]:
            raise ValueError("Published U-Net predictions changed")
        rows = [r for r in truth["measurements"] if r["site"] == site]
        with (
            np.load(additional, allow_pickle=False) as b,
            np.load(
                jump / "issued" / str(site) / "forecasts.npz", allow_pickle=False
            ) as a,
        ):
            if not np.array_equal(a["ids"], b["ids"]) or b["ids"].tolist() != [
                r["id"] for r in rows
            ]:
                raise ValueError("Physical field order changed")
            names = a["names"].tolist() + ["aisegcell/" + k for k in b["names"]]
            values = np.concatenate((a["values"], b["values"]))
        dates = [r["date"] for r in rows]
        out[str(site)] = {}
        for endpoint in ("count", "including_edges"):
            y = [r[endpoint] for r in rows]
            out[str(site)][endpoint] = {
                "numerical": evaluate(
                    names,
                    values,
                    y,
                    dates,
                    original["nominee"],
                    seed=540054 + site,
                    family=54,
                ),
                "paired_dates": exact_date_margins(
                    names, values, y, dates, original["nominee"]
                ),
            }
    protected_json(
        root / "scores.json",
        {
            "primary_release_sha256": primary,
            "supplement_sha256": digest(root / "seal.json"),
            "physical_truth_sha256": digest(truth_path),
            "sites": out,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jump", type=Path)
    parser.add_argument("original", type=Path)
    parser.add_argument("action", choices=("pilot", "issue", "publish", "score"))
    args = parser.parse_args()
    if args.action == "score":
        score(args.jump)
    elif args.action == "publish":
        publish(args.jump)
    else:
        issue(args.jump, args.original, args.action == "pilot")
