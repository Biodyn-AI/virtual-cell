"""Score frozen total-RB profiles against Zhang Fig. 1b/3a and Hong Fig. 3C."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np


FILES = {
    "41467_2023_43716_MOESM6_ESM.xlsx": "46a6e7e00d67fab388baef22fb8b9bf027d744f1e2022840bb0c51397296885f",
    "zhang-fig3.png": "d35658931d71aa77127b07b52bfa3eaa6a04ef32c4d22fb34e401a645afd15bd",
    "hong-fig3.png": "a266b97fa495b115763aa5efddc5a3f285d7e254b89fd0b9b1e45c2d4d4e7542",
    "rb_phase_total_frozen.json.gz": "dce9228dd0ff2d299eec1202dcb406e767e95192804bc6be750adeeea0790e56",
    "rb_phase_zhang_frozen.json.gz": "702e43319157aba5f9f6c4137293bd73cbff165971a032709889db1b82fb40b0",
}


def workbook_endpoints(path):
    with ZipFile(path) as book:
        strings = ["".join(s.itertext()) for s in ElementTree.fromstring(book.read("xl/sharedStrings.xml"))]
        sheet = ElementTree.fromstring(book.read("xl/worksheets/sheet1.xml"))
        fields = {}
        for cell in sheet.findall(".//{*}c"):
            value = cell.find("{*}v")
            if value is not None:
                fields[cell.get("r")] = strings[int(value.text)] if cell.get("t") == "s" else float(value.text)
    assert fields["B2"] == "Figure 1b" and fields["C5"] == "Rb intensity"
    assert fields["C6"].strip() == "GAPDH intensity"
    observations = {}
    for untreated,drug in [("D","E"),("F","G"),("H","I")]:
        ratio = fields[drug+"5"] / fields[drug+"6"] / (fields[untreated+"5"] / fields[untreated+"6"])
        np.testing.assert_allclose(ratio, fields[drug+"8"])
        observations[fields[untreated+"3"]] = ratio
    return observations


def score(source, folder):
    for name,digest in FILES.items():
        at = folder if name.endswith(".gz") else source
        if sha256((at/name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected source file: {name}")
    initial = json.loads(gzip.decompress((folder/"rb_phase_zhang_frozen.json.gz").read_bytes()))
    frozen = json.loads(gzip.decompress((folder/"rb_phase_total_frozen.json.gz").read_bytes()))
    blot = workbook_endpoints(source/"41467_2023_43716_MOESM6_ESM.xlsx")
    first = dict(initial["GAPDH_normalized_proxy"])
    first["other_two_lines_in_same_blot"] = float(np.mean([blot["RPE1"],blot["HS68"]]))
    # Repeated printed labels are the only numeric data in Fig. 3a. The source
    # workbook sheet for this panel contains its title and a drawing.
    zhang = {"MCF10A":[.2,.3,.2],"RPE1":[.2,.1,.1]}
    # Read the center of the white palbociclib-only bars on the frozen image.
    # Coordinates are original pixels. Bars/line widths give ~±2 px (~0.013).
    hong_y = {"T24":[555,574,598,609],"RT112":[548,578,600,611]}
    zero, one = 659., 503.5
    hong = {k:((zero-np.array(y))/(zero-one)).tolist() for k,y in hong_y.items()}
    report = {"source_sha256":FILES,"Zhang_1b_measured":blot,"Zhang_1b_predictions":first,
              "Zhang_1b_MCF10A_abs_error":{k:abs(v-blot["MCF-10A"]) for k,v in first.items()},
              "Hong_digitization":{"axis_y_0":zero,"axis_y_1":one,"bar_y":hong_y},"series":{}}
    for study,observations,times in [("Zhang",zhang,[24,48,72]),("Hong",hong,[4,8,12,24])]:
        for line,targets in observations.items():
            idx = [frozen["hours"].index(t) for t in times]
            curves = {name:np.asarray(v)[idx] for name,v in frozen["curves"].items()}
            sister = next(k for k in observations if k != line)
            curves["same_experiment_other_line"] = np.asarray(observations[sister])
            errors = {k:float(np.mean(np.abs(v-targets))) for k,v in curves.items()}
            native = frozen["native_0_to_48"]
            eligible = [i for i in idx if i < len(native)]
            native_pred = [native[i] for i in eligible]
            report["series"][study+"/"+line] = {"hours":times,"observed":targets,"predicted":{k:v.tolist() for k,v in curves.items()},
                                                "mae":errors,"native_eligible_hours":[frozen["hours"][i] for i in eligible],
                                                "native_predicted":native_pred,"native_mae_eligible":float(np.mean(np.abs(np.array(native_pred)-targets[:len(eligible)])))}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("results",type=Path)
    parser.add_argument("output",type=Path)
    arg = parser.parse_args()
    arg.output.write_text(json.dumps(score(arg.source,arg.results),sort_keys=True,indent=2,allow_nan=False)+"\n")
