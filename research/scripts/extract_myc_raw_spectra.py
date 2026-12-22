"""Select MYC-compatible and prespecified control spectra from a streaming Thermo mzML."""

import argparse
import base64
from bisect import bisect_left, bisect_right
from collections import Counter, OrderedDict
import gzip
from hashlib import blake2s
import json
from math import isfinite
from pathlib import Path
import re
import sys
from xml.etree import ElementTree as ET
import zlib

import numpy as np

PROTON = 1.0072764666
ISOTOPE = 1.003354835
RESIDUES = dict(
    zip(
        "ARNDCEQGHILKMFPSTWYV",
        [
            71.037114,
            156.101111,
            114.042927,
            115.026943,
            103.009185,
            129.042593,
            128.058578,
            57.021464,
            137.058912,
            113.084064,
            113.084064,
            128.094963,
            131.040485,
            147.068414,
            97.052764,
            87.032028,
            101.047679,
            186.079313,
            163.063329,
            99.068414,
        ],
    )
)
REPORTER_MZ = dict(
    zip(
        (
            "126",
            "127N",
            "127C",
            "128N",
            "128C",
            "129N",
            "129C",
            "130N",
            "130C",
            "131N",
            "131C",
            "132N",
            "132C",
            "133N",
            "133C",
            "134N",
            "134C",
            "135N",
        ),
        (
            126.127726,
            127.124761,
            127.131081,
            128.128116,
            128.134436,
            129.131471,
            129.137790,
            130.134825,
            130.141145,
            131.138180,
            131.144500,
            132.141535,
            132.147855,
            133.144890,
            133.151211,
            134.148245,
            134.154557,
            135.151592,
        ),
    )
)


def peptide_mass(sequence):
    return 18.010565 + sum(RESIDUES[aa] for aa in sequence) + 304.207146 * (1 + sequence.count("K"))


def target_masses(sequences):
    masses = set()
    for sequence in sequences:
        base = peptide_mass(sequence)
        for oxidation in range(min(sequence.count("M"), 2) + 1):
            for phosphate in range(min(sum(sequence.count(c) for c in "STY"), 2 - oxidation) + 1):
                for isotope in range(3):
                    masses.add(base + oxidation * 15.994915 + phosphate * 79.966331 + isotope * ISOTOPE)
    return sorted(masses)


def mass_match(mz, charge, masses):
    if not isfinite(mz) or charge <= 0:
        raise ValueError("Invalid precursor mass or charge")
    mass = (mz - PROTON) * charge
    tolerance = mass * 35e-6
    return bisect_left(masses, mass - tolerance) < bisect_right(masses, mass + tolerance)


def reporter_levels(masses, abundances):
    signals = {}
    for channel, center in REPORTER_MZ.items():
        tol = center * 10e-6
        i, j = bisect_left(masses, center - tol), bisect_right(masses, center + tol)
        signals[channel] = float(max(abundances[i:j], default=0))
    return signals


def cvs(node):
    return {a.get("accession"): a.get("value") for a in node.iterfind("./{*}cvParam")}


def arrays(spectrum):
    output = {}
    for child in spectrum.findall("./{*}binaryDataArrayList/{*}binaryDataArray"):
        attrs = cvs(child)
        key = "mz" if "MS:1000514" in attrs else "intensity" if "MS:1000515" in attrs else None
        if key is None:
            continue
        encoded = base64.b64decode(child.findtext("./{*}binary", ""))
        if "MS:1000574" in attrs:
            encoded = zlib.decompress(encoded)
        precision = "<f8" if "MS:1000523" in attrs else "<f4" if "MS:1000521" in attrs else None
        if precision is None:
            raise ValueError("Unsupported binary precision")
        output[key] = np.frombuffer(encoded, dtype=precision)
    if len(output["mz"]) != len(output["intensity"]) or np.any(np.diff(output["mz"]) < 0):
        raise ValueError("Invalid centroid peak arrays")
    return output["mz"], output["intensity"]


def extract(stream, fraction, sequences, mgf, records, requested_scans=None):
    recent = OrderedDict()
    counters = Counter()
    masses = target_masses(sequences)
    for _, spec in ET.iterparse(stream, events=("end",)):
        if not spec.tag.endswith("}spectrum"):
            continue
        sid = spec.get("id")
        scan = int(re.search(r"scan=(\d+)", sid).group(1))
        level = int(cvs(spec)["MS:1000511"])
        counters["MS" + str(level)] += 1
        if level == 1:
            recent[sid] = arrays(spec)
            if len(recent) > 16:
                recent.popitem(last=False)
        if level == 2:
            precursor = spec.find("./{*}precursorList/{*}precursor")
            ref = precursor.get("spectrumRef")
            selected = cvs(precursor.find("./{*}selectedIonList/{*}selectedIon"))
            isolation = cvs(precursor.find("./{*}isolationWindow"))
            mz = float(selected["MS:1000744"])
            charge = int(selected.get("MS:1000041") or 0)
            match = any(mass_match(mz, z, masses) for z in ([charge] if charge else range(2, 7)))
            # The consecutive scan number alone can track a FAIMS cycle. Hash it
            # with the fraction ID to sample approximately 4% independently of CV.
            control = (
                int.from_bytes(blake2s(f"{fraction}/{scan}".encode(), digest_size=4).digest(), "big") % 25
                == 0
            )
            retain = (match or control) if requested_scans is None else scan in requested_scans
            if retain:
                peaks, intensities = arrays(spec)
                center = float(isolation["MS:1000827"])
                lower = float(isolation["MS:1000828"])
                upper = float(isolation["MS:1000829"])
                survey = []
                if ref in recent:
                    smz, sa = recent[ref]
                    i, j = np.searchsorted(smz, [center - lower - 0.1, center + upper + 0.1])
                    survey = [[float(x), float(y)] for x, y in zip(smz[i:j], sa[i:j])]
                else:
                    counters["missing_parent"] += 1
                rt = float(cvs(spec.find("./{*}scanList/{*}scan"))["MS:1000016"])
                name = f"Prot{fraction}.{scan}.{scan}.{charge}"
                mgf.write(
                    f"BEGIN IONS\nTITLE={name}\nSCANS={scan}\nRTINSECONDS={rt*60:.4f}\nPEPMASS={mz:.8f}\n"
                )
                if charge:
                    mgf.write(f"CHARGE={charge}+\n")
                mgf.writelines(f"{x:.6f} {y:.6g}\n" for x, y in zip(peaks, intensities) if x >= 150 and y > 0)
                mgf.write("END IONS\n")
                records.write(
                    json.dumps(
                        dict(
                            scan=scan,
                            fraction=fraction,
                            charge=charge,
                            reported_mz=mz,
                            isolation_center=center,
                            lower=lower,
                            upper=upper,
                            rt_minutes=rt,
                            parent_ref=ref,
                            candidate_mass=match,
                            random_control=control,
                            parent_peaks=survey,
                            reporters=reporter_levels(peaks, intensities),
                        ),
                        separators=(",", ":"),
                        allow_nan=False,
                    )
                    + "\n"
                )
                counters["selected"] += 1
                counters["mass_selected"] += int(match)
                counters["random_control"] += int(control)
        spec.clear()
    if requested_scans is not None and counters["selected"] != len(requested_scans):
        raise ValueError("Requested tandem acquisition absent from original")
    if not counters["MS1"] or not counters["MS2"] or not counters["selected"]:
        raise ValueError("Incomplete or empty run")
    counts = dict(counters)
    if requested_scans is not None:
        counts["requested_scans"] = sorted(requested_scans)
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fraction", type=int)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--panel", type=Path, help="Use a separately registered peptide panel")
    parser.add_argument("--only-scans", type=int, nargs="+", help="Retain only these independently specified native scan numbers")
    args = parser.parse_args()
    folder = args.folder
    panel_path = args.panel or Path(__file__).resolve().parents[1] / "results/myc_mclean_tmt_24h.json"
    prior = json.loads(panel_path.read_bytes())
    with (
        (folder / "selected.mgf").open("x") as mgf,
        gzip.open(folder / "reporter-scans.jsonl.gz", "xt") as records,
    ):
        counts = extract(
            sys.stdin.buffer, args.fraction, [v["sequence"] for v in prior["peptides"]], mgf, records,
            requested_scans=set(args.only_scans) if args.only_scans else None,
        )
    (folder / "scan-counts.json").write_text(json.dumps(counts, indent=2) + "\n")
