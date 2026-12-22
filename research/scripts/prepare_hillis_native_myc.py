"""Produce reporter-blind fragment spectra and the registered Hillis Comet settings."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys
from xml.etree import ElementTree as ET

from extract_myc_raw_spectra import arrays, cvs
from search_myc_raw_fraction import FROZEN, checksum, relocate_database


def masked_mgf(stream, plex, output):
    counts = Counter()
    for _, spectrum in ET.iterparse(stream, events=("end",)):
        if not spectrum.tag.endswith("}spectrum"):
            continue
        level = int(cvs(spectrum)["MS:1000511"])
        counts[f"MS{level}"] += 1
        if level == 2:
            scan = int(re.search(r"scan=(\d+)", spectrum.get("id")).group(1))
            ion = cvs(spectrum.find("./{*}precursorList/{*}precursor/{*}selectedIonList/{*}selectedIon"))
            charge = int(ion.get("MS:1000041") or 0)
            mz = float(ion["MS:1000744"])
            rt = spectrum.find('./{*}scanList/{*}scan/{*}cvParam[@accession="MS:1000016"]')
            scale = {"UO:0000010": 1, "UO:0000031": 60, None: 60}[rt.get("unitAccession")]
            seconds = float(rt.get("value")) * scale
            output.write(f"BEGIN IONS\nTITLE={plex}.{scan}.{scan}.{charge}\nSCANS={scan}\n"
                         f"RTINSECONDS={seconds:.4f}\nPEPMASS={mz:.8f}\n")
            if charge:
                output.write(f"CHARGE={charge}+\n")
            masses, intensities = arrays(spectrum)
            # TMT reporters stop below 132 m/z. Searchers only see sequencing fragments.
            output.writelines(f"{mass:.6f} {strength:.6g}\n"
                              for mass, strength in zip(masses, intensities) if mass >= 150 and strength > 0)
            output.write("END IONS\n")
            counts["written"] += 1
        spectrum.clear()
    if not counts["MS1"] or not counts["written"] or counts["written"] != counts["MS2"]:
        raise ValueError("Complete MS1/MS2 acquisition required")
    return dict(counts)


def hillis_settings(template, database):
    settings = relocate_database(template, database)
    changes = {"add_Nterm_peptide": "229.162932", "add_K_lysine": "229.162932",
               "spectrum_batch_size": "2000", "isotope_error": "4"}
    if re.search(r"^add_C_cysteine\s*=", template, re.MULTILINE):
        changes["add_C_cysteine"] = "57.021464"
    for key, value in changes.items():
        # Retain the template's isotope legend and spacing for file-based comparisons.
        settings, count = re.subn(rf"^({key}\s*=\s*)[^\s#]+", lambda match: match[1] + value,
                                  settings, flags=re.MULTILINE)
        if count != 1:
            raise ValueError(f"Expected one setting for {key}")
    return settings


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plex", choices=list("ABCD"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("template", type=Path)
    parser.add_argument("database", type=Path)
    args = parser.parse_args()
    if checksum(args.template) != FROZEN["params"] or checksum(args.database) != FROZEN["database"]:
        raise ValueError("Unexpected registered search inputs")
    args.folder.mkdir(exist_ok=True, parents=True)
    with (args.folder / "masked.mgf").open("x") as output:
        counts = masked_mgf(sys.stdin.buffer, args.plex, output)
    (args.folder / "counts.json").write_text(json.dumps(counts, sort_keys=True) + "\n")
    (args.folder / "hillis.params").write_text(hillis_settings(args.template.read_text(), args.database.resolve()))
