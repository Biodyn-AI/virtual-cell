"""Audit MCF10A isotope-flux units against independently signed glycolysis forecasts."""
import argparse
import math
from pathlib import Path
from xml.etree import ElementTree

from score_flat90_transfer import RESULTS, read_json, require, save, sha


def per_1000_cells(nmol_per_million_per_pL_second, per_cell_volume_pL):
    if not math.isfinite(nmol_per_million_per_pL_second) or nmol_per_million_per_pL_second < 0:
        raise ValueError("Invalid source tracer flux")
    if not math.isfinite(per_cell_volume_pL) or per_cell_volume_pL <= 0:
        raise ValueError("Positive mean individual cell volume required")
    # Conversion from nmol to pmol cancels the change from 1 million to 1,000 cells.
    glucose = nmol_per_million_per_pL_second * per_cell_volume_pL * 60.
    return dict(glucose=glucose, glycolytic_ATP_equivalent=2*glucose)


def run(path):
    files = {"Michaels.xml":"2487469141019e4f9e45b8c0b36d1a9e64aa0037179c9edbdc22ba1f3db35d9b",
             "Michaels-figure3.jpg":"e6050f454e96fb8d182f6e5fe3291a5bc483c5bab755f4abb5bf0cf436e49bae",
             "Michaels-supplement.docx":"ddcdd7c4ffbea26caa9618fbf37c5f2d00ee1a0d5b3c74c5163a5188af0a7f0b"}
    require(all(sha(path/n)==digest for n,digest in files.items()), "Source experiment changed")
    paper = ElementTree.parse(path/"Michaels.xml")
    paragraphs = [" ".join("".join(x.itertext()).split()) for x in paper.findall(".//{*}p")]
    require(any("normalised to cell number (106) and cell volume (pL)" in p for p in paragraphs)
            and any("MCF-10A cells was 0.020 ± 0.003" in p for p in paragraphs)
            and any("multiplied by the number of moles of glucose added" in p for p in paragraphs),
            "Printed flux, cell-number basis or fitted glucose quantity differs")
    glucose = .020
    spread = .003
    volume = 3.07
    observed = per_1000_cells(glucose,volume)
    signed = RESULTS/"maycotte_atp_tight_bounded.json.gz"
    require(sha(signed)=="eacdcb4675f0f2f532feec9081b6bf3eddaac3603fa8b5c7d2ede20b1eef4152", "Changed signed forecast")
    scenarios = {}
    for arm, scenario in read_json(signed)["arms"].items():
        assay = scenario["assay"]
        point = assay["profiles"][assay["accepted_minutes"].index(30)]
        rates = point["reaction_M_per_min"]
        scale = 5250.
        scenarios[arm] = dict(glucose_import=scale*rates["GLUT"], lactate_export=scale*rates["MCT"],
            hexokinase=scale*rates["HK1"], glycolytic_ATP=scale*point["ATP_ledger_M_per_min"]["net_glycolytic_ATP"],
            glucose_equivalent_from_lactate=scale*rates["MCT"]/2)
    return dict(source_sha256=files, parental_vehicle_n=9, source_flux_mean=glucose, source_flux_SD=spread,
                published_volume_pL=dict(mean=volume,SD=.17,n=9), per_1000_cells_per_minute=observed,
                rate_SD_at_mean_volume=per_1000_cells(spread,volume),
                rate_volume_sensitivity=[per_1000_cells(glucose,volume+d) for d in (-.17,.17)],
                existing_forecast_sha256=sha(signed), cross_protocol_comparison=scenarios,
                assay_difference="Michaels withdrew EGF/insulin for 16h, then resuspended cells in labeled 10 mM glucose; "
                "the signed adherent growth protocol exchanges hormones at assay start. Native fluxes are unlabeled.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    save(RESULTS/"michaels_glucose_tracer_rate.json.gz", run(parser.parse_args().source))
