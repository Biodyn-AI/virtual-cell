"""Map independent OpenMS isotope-pair features to single-gene PEAKS identifications."""

import bisect
import re
from collections import defaultdict

import numpy as np
from lxml import etree

PROTON = 1.007276466621
K8 = 8.014199
R10 = 10.008269


def scan_times(mzml):
    times = {}
    for _, spectrum in etree.iterparse(str(mzml), events=("end",), tag="{*}spectrum"):
        scan = int(spectrum.get("id").rsplit("scan=", 1)[1])
        start = next(
            c for c in spectrum.iter("{*}cvParam") if c.get("accession") == "MS:1000016"
        )
        unit = start.get("unitName")
        if unit not in ("second", "minute"):
            raise ValueError(f"Unknown instrument time unit {unit}")
        times[scan] = float(start.get("value")) * (60 if unit == "minute" else 1)
        spectrum.clear()
    return times


def identifications(pepxml, times):
    for _, spectrum in etree.iterparse(
        str(pepxml), events=("end",), tag="{*}spectrum_query"
    ):
        rt = times[int(spectrum.get("start_scan"))]
        charge = int(spectrum.get("assumed_charge"))
        for hit in spectrum.iter("{*}search_hit"):
            if hit.get("hit_rank") != "1" or charge not in (2, 3, 4):
                continue
            confidence = next(
                (
                    float(v.get("value"))
                    for v in hit.iter("{*}search_score")
                    if v.get("name") == "confidence"
                ),
                0.0,
            )
            if confidence < 0.99:
                continue
            genes = {
                tuple(re.findall(r"\bGN=(\S+)", record.get("protein_descr", "")))
                for record in [hit, *hit.iter("{*}alternative_protein")]
            }
            if len(genes) != 1:
                continue
            gene = next(iter(genes))
            if len(gene) != 1:
                continue
            sequence = hit.get("peptide")
            label_delta = sequence.count("K") * K8 + sequence.count("R") * R10
            mod = hit.find("{*}modification_info")
            peptide = mod.get("modified_peptide") if mod is not None else sequence
            observed_delta = (
                peptide.count("K(+8.01)") * K8 + peptide.count("R(+10.01)") * R10
            )
            if label_delta == 0 or (
                observed_delta and not np.isclose(observed_delta, label_delta)
            ):
                continue
            light = (
                float(hit.get("calc_neutral_pep_mass")) - observed_delta
            ) / charge + PROTON
            yield charge, light, light + label_delta / charge, rt, gene[0], sequence
        spectrum.clear()


def pairs(consensus):
    for _, feature in etree.iterparse(
        str(consensus), events=("end",), tag="{*}consensusElement"
    ):
        channels = {v.get("map"): v for v in feature.iter("{*}element")}
        if set(channels) == {"0", "1"}:
            light, heavy = channels["0"], channels["1"]
            light_mz, heavy_mz = float(light.get("mz")), float(heavy.get("mz"))
            if heavy_mz <= light_mz:
                raise ValueError("The deposited heavy partner must have greater m/z")
            yield (
                int(light.get("charge")),
                light_mz,
                heavy_mz,
                float(light.get("rt")),
                float(light.get("it")),
                float(heavy.get("it")),
            )
        feature.clear()


def assign(features, psms, *, permitted=None, old_is_heavy=True, retain_peptides=False):
    # Match both isotope channels and the retention time, ignoring ambiguous feature identifications.
    ppm = 10e-6
    indexed = defaultdict(list)
    for charge, light, heavy, rt, gene, peptide in psms:
        indexed[charge].append((light, heavy, rt, gene, peptide))
    for bucket in indexed.values():
        bucket.sort()
    masses = {z: [row[0] for row in rows] for z, rows in indexed.items()}
    fractions = defaultdict(list)
    ambiguous = features_total = 0
    for z, light, heavy, rt, lo, hi in features:
        features_total += 1
        if z not in indexed or lo <= 0 or hi <= 0:
            continue
        start = bisect.bisect_left(masses[z], light * (1 - ppm))
        end = bisect.bisect_right(masses[z], light * (1 + ppm))
        ids = {
            (gene, seq)
            for _, heavy_ref, scan, gene, seq in indexed[z][start:end]
            if abs(heavy - heavy_ref) <= heavy * ppm and abs(rt - scan) <= 20
        }
        if len(ids) == 1:
            key = next(iter(ids))
            # Keep every alternative identification in the ambiguity check. Only then authorize a gene's ratio.
            if permitted is not None and key[0] not in permitted:
                continue
            old = hi if old_is_heavy else lo
            fractions[key].append(old / (hi + lo))
        elif ids:
            ambiguous += 1
    by_gene = defaultdict(list)
    for (gene, _), measurements in fractions.items():
        by_gene[gene].append(np.median(measurements))
    metadata = {
        g: {
            "peptides": len(v),
            "peptide_mad": float(np.median(np.abs(v - np.median(v)))),
        }
        for g, v in by_gene.items()
        if len(v) >= 2
    }
    output = {
        "genes": {g: float(np.median(by_gene[g])) for g in metadata},
        "per_gene": metadata,
        "peptides": len(fractions),
        "paired_features": features_total,
        "ambiguous": ambiguous,
    }

    if retain_peptides:
        output["peptide_ratios"] = [
            [gene, seq, float(np.median(v))]
            for (gene, seq), v in sorted(fractions.items())
        ]
    return output
