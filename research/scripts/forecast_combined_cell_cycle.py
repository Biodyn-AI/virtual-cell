"""Run or export the fixed 24-target growth and mixed transcription model."""
import argparse
from hashlib import sha256
from pathlib import Path

from fit_e2f_cycle_promoters import FIT, GRIDS
from fit_erk_rna_response import ROOT, background, forecast
from native_rna_coverage import read, write
from vhcell.broad_rna_promoters import PANEL
from vhcell.e2f_cycle_promoters import TARGETS, apply_cycle_gain
from vhcell.rna_regulation_profiles import build_research_profile


def combined_model():
    source=background()
    parent, prior=build_research_profile(source,"mixed",ROOT/"results")
    fit=read(FIT)
    if fit["chosen_gain"]!=16 or sha256(apply_cycle_gain(source,16).encode()).hexdigest()!=fit["fitted_sbml_sha256"]:
        raise ValueError("Four-promoter calibration no longer matches its frozen experiment")
    return apply_cycle_gain(parent,fit["chosen_gain"]),prior


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    action=parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--export-sbml",type=Path)
    action.add_argument("--forecast",type=Path)
    args=parser.parse_args()
    model,prior=combined_model()
    if args.export_sbml:
        with args.export_sbml.open("x") as dest:
            dest.write(model)
    else:
        times=sorted(set().union(*GRIDS.values()))
        genes=sorted(set(PANEL)|set(TARGETS))
        if len(genes)!=24:
            raise ValueError("Expected disjoint 20- and four-gene promoter panels")
        report=forecast(model,genes,"joint_external",protocol=(48,3.12,times))
        report["models"]["mixed_cycle"]=report["models"].pop("erk_gene_gain")
        report.update(cohort_grids=GRIDS, parent=prior, four_gene_fit_sha256=sha256(FIT.read_bytes()).hexdigest())
        write(args.forecast,report)
