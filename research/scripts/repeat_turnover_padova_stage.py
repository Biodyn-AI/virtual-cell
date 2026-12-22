"""Ingest the ten registered Padova physical samples, then publish the authorized protein subset."""

import argparse
import ftplib
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from repeat_turnover_6to7_acquire import fetch
from repeat_turnover_multichemistry_data import main, permitted_genes, publish_stage
from repeat_turnover_padova_measure import assemble, physical, registered


def acquire(path, record, host):
    spec = {"url": record["ftp"], "bytes": record["bytes"]}
    try:
        fetch((path, spec), transport="ftp", via=host)
    except (*ftplib.all_errors, ValueError):
        # The second path independently checks the deposit length and resumes
        # only acknowledged bytes. The native reader still enforces the PRIDE SHA-1.
        fetch((path, spec), transport="ftp")


def stage(root, study, phase, gene_map, host, workers, wait_for_early=False):
    permitted_genes(study, "padova", phase)
    records = registered(root, phase)

    def donor(row):
        path = root / "source" / row["name"]
        if wait_for_early and phase == "early":
            # Other resumable public-source clients can stage the original large files.
            # The physical reader revalidates the final bytes against the PRIDE SHA-1.
            while not path.is_file():
                time.sleep(10)
        if not path.is_file():
            acquire(path, row, host)
        physical(root, study, phase, row["subject"], gene_map)
        print("Measured", phase, "donor", row["subject"], flush=True)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(donor, records))
    assemble(root, phase)
    native = root / f"padova_{phase}.npz"
    if phase == "early":
        main(study, "padova", native, root / "source/donor_conditions.json")
    else:
        publish_stage(study, "padova", native, phase)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("study", type=Path)
    cli.add_argument("stage", choices=["early", "calibration", "held"])
    cli.add_argument("gene_map", type=Path)
    cli.add_argument("--host", default="ihor1")
    cli.add_argument("--workers", type=int, default=3)
    cli.add_argument("--wait-for-early", action="store_true")
    args = cli.parse_args()
    stage(
        args.root,
        args.study,
        args.stage,
        args.gene_map,
        args.host,
        args.workers,
        args.wait_for_early,
    )
