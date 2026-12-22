"""Audit each Columbia culture's registered port contents without reading instrument rates."""

import argparse
import gzip
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile
from repeat_dry_mass_score import immutable


def port_contents(group, ports):
    records = []
    for inj in group.findall(".//InjectionCondition/Injections/PortInjection"):
        if inj.findtext("Port/PortLocation", "") not in ports:
            continue
        for item in inj.findall("PortContents/PortContent"):
            records.append(
                {
                    k: item.findtext(k, "") or ""
                    for k in (
                        "ReagentName",
                        "PortLocation",
                        "PortConcentration",
                        "PortConcentrationUnit",
                    )
                }
            )
    return records


def review(root):
    folder = root / "Columbia"
    source = json.loads((folder / "source_registry.json").read_text())
    output = {}
    with zipfile.ZipFile(
        root / "source/Columbia/Seahorse_bioenergetics_raw_data.zip"
    ) as archive:
        for plate, record in source["matched_plates"].items():
            checks = []
            for name in record["originals"]:
                doc = ET.fromstring(gzip.decompress(archive.read(name)))
                step = next(
                    (
                        x
                        for x in doc.findall("Protocol/InjectionInstruction")
                        if x.findtext("IsEnabled") != "false"
                        and x.findtext("InstructionName", "").strip().lower()
                        in ("oligo", "oligomycin", "oligomycin a")
                    ),
                    None,
                )
                if step is None:
                    raise ValueError("Missing intended native injection in " + name)
                ports = {
                    el.text for el in step.findall("AssociatedPorts/PortLocations")
                }
                groups = {
                    g.findtext("GroupName", ""): port_contents(g, ports)
                    for g in doc.findall("Groups/WellGroup")
                    if g.findtext("IsBackground") != "true"
                }
                checks.append(
                    {
                        "native": name,
                        "ports": sorted(ports),
                        "groups": groups,
                        "plate_strategy": (
                            port_contents(
                                doc.find("AssayStrategies/InjectionStrategy"), ports
                            )
                            if doc.find("AssayStrategies/InjectionStrategy") is not None
                            else []
                        ),
                    }
                )
            output[plate] = checks
    immutable(folder / "injection_metadata.json", output)
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    a = p.parse_args()
    print(len(review(a.root)), "Wave plate configurations checked")
