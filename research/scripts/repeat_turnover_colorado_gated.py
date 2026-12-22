"""Stage calibrated or released Colorado 24-hour isotope fractions for permitted protein identities."""

import argparse
from pathlib import Path

from repeat_turnover_colorado_measure import assemble, physical
from repeat_turnover_colorado_source import fetch_stage
from repeat_turnover_multichemistry_data import permitted_genes, publish_stage


def process(root, study, state, stage, gene_map, converter, host):
    site = "colorado" if state == "normal" else "colorado_diff"
    permitted_genes(study, site, stage)
    fetch_stage(root, state, host, stage, study)
    for series in (1, 2):
        physical(root, state, series, 24, gene_map, converter, study=study, stage=stage)
    assemble(root, state, stage, 24, study)
    publish_stage(study, site, root / f"{state}_{stage}.npz", stage)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("study", type=Path)
    cli.add_argument("state", choices=["normal", "differentiate"])
    cli.add_argument("stage", choices=["calibration", "held"])
    cli.add_argument("gene_map", type=Path)
    cli.add_argument("converter", type=Path)
    cli.add_argument("--host", default="ihor1")
    a = cli.parse_args()
    process(a.root, a.study, a.state, a.stage, a.gene_map, a.converter, a.host)
