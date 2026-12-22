"""Freeze molecular forecasts from the original Harvard nuclear imaging screen."""
import argparse
from collections import defaultdict
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from lineage_clock import load, save
from rb_independent_division import digest

IMAGING_SHA = "ed930c23993e74fa59f2e5dba7d94dc7a9066ca9f8121305abad883820aa6e8c"
CLOCK_SHA = "9f10d1404e03276a2bc152ce6a5f49335b6f419324b3224572e1b4aeb14e82c6"
CHANNELS = {"pRB": ("Cy3_0002", "201297; 201335; 201336"),
            "Ki67": ("FITC_0004", "201296"), "mitotic_H3": ("Cy3_0003", "201294")}
GRIDS = (41, 48)


def growth_change(fraction, vehicle, rate, hours):
    """Relative log2 count change for indefinitely expanding and static compartments."""
    if not (0 <= fraction <= 1 and 0 <= vehicle <= 1 and rate >= 0 and hours > 0):
        raise ValueError("Invalid marker fraction, rate or forecast duration")
    extra = np.expm1(rate * hours)
    return float(np.log2((1 + fraction * extra) / (1 + vehicle * extra)))


def fixed_observations(source):
    from openpyxl import load_workbook

    if digest(source) != IMAGING_SHA:
        raise ValueError("Unexpected source microscopy ZIP")
    samples = defaultdict(lambda: defaultdict(list))
    with ZipFile(source) as archive:
        def workbook(part):
            stream = BytesIO(archive.read(f"HMS_Dataset_20304_{part}.xlsx"))
            return load_workbook(stream, read_only=True, data_only=True)

        key = workbook("antibody_LUT")
        try:
            lookup = {r[0]: str(r[4]) for r in key.active.values}
            if any(lookup[channel] != identity for channel, identity in CHANNELS.values()):
                raise ValueError("Antibody identity or channel differs from the original LUT")
        finally:
            key.close()
        book = workbook("data_file")
        try:
            rows = iter(book["MCF10A_24h_Nuclear"].values)
            header = next(rows)
            idx = [header.index(name) for name in ("DrugName", "Conc", "well", "Field", "Cell no.")]
            channels = [header.index(channel) for channel, _ in CHANNELS.values()]
            seen = set()
            for row in rows:
                name, dose, well, field, cell = (row[i] for i in idx)
                if name is None:
                    continue
                identity = (well, field, cell)
                if identity in seen:
                    raise ValueError("Repeated cell identity in a fixed well and field")
                seen.add(identity)
                samples[name, float(dose)][well].append([float(row[i]) for i in channels])
        finally:
            book.close()
    # The cutoff is defined by pooled control nuclei. Well-level marker fractions
    # and medians then get equal weight, including the four separate vehicle wells.
    vehicle = np.concatenate(list(samples["DMSO", 0.].values()))
    quantiles = {"pRB": [.1, .25, .5], "Ki67": [.25], "mitotic_H3": [.95]}
    thresholds = {name: np.quantile(vehicle[:, j], quantiles[name]).tolist()
                  for j, name in enumerate(CHANNELS)}
    measured = {}
    for condition, wells in samples.items():
        arrays = [np.asarray(v) for v in wells.values()]
        if not all(np.isfinite(a).all() for a in arrays):
            raise ValueError("Nonfinite nuclear marker reading")
        fractions = {name: [float(np.mean([(a[:, j] > cut).mean() for a in arrays]))
                            for cut in thresholds[name]] for j, name in enumerate(CHANNELS)}
        measured[condition] = dict(wells=sorted(wells), cells=sum(map(len, arrays)), fractions=fractions,
                                   median_pRB=float(np.mean([np.median(a[:, 0]) for a in arrays])))
    return measured, thresholds


def freeze(source, clock, native):
    if digest(clock) != CLOCK_SHA:
        raise ValueError("Unexpected independent Min intermitotic distribution")
    rate = load(clock)["laws"]["fig1_checked_complete"]["rate"]
    observed, thresholds = fixed_observations(source)
    vehicle = observed["DMSO", 0.]
    kinetics = load(native)["readings"]
    records = []
    for (drug, dose), record in sorted(observed.items()):
        if drug == "DMSO":
            continue
        readings = record["fractions"]
        control = vehicle["fractions"]
        median_ratio = record["median_pRB"] / vehicle["median_pRB"]
        native_ratio = None
        predictions = {}
        for end in GRIDS:
            hours = end - 24
            methods = {}
            for label, marker, quant in (("pRB", "pRB", 1), ("pRB_q10", "pRB", 0),
                                        ("pRB_q50", "pRB", 2), ("Ki67", "Ki67", 0),
                                        ("mitotic_H3", "mitotic_H3", 0)):
                methods[label] = growth_change(readings[marker][quant], control[marker][quant], rate, hours)
            f, f0 = readings["pRB"][1], control["pRB"][1]
            methods.update(pRB_continuing=float(rate * hours * (f - f0) / np.log(2)),
                           direct_pRB=float(np.log2(median_ratio)), persistence=0.)
            if drug == "Palbociclib":
                dose_model = kinetics[str(dose)]
                native_ratio = dose_model["abundance"] / kinetics["0.0"]["abundance"]
                for key, ratio in (("native_pRB", native_ratio), ("occupancy", dose_model["retention"])):
                    methods[key] = growth_change(min(1., f0 * ratio), f0, rate, hours)
            predictions[str(end)] = methods
        records.append(dict(drug=drug, dose=dose, **record, predictions=predictions,
                            measured_pRB_ratio=median_ratio, native_pRB_ratio=native_ratio))
    return dict(records=records, vehicle=vehicle, thresholds=thresholds, hourly_rate=rate,
                source_sha256=digest(source), clock_sha256=digest(clock), native_sha256=digest(native))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "clock", "native", "out"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    save(args.out, freeze(args.source, args.clock, args.native))
