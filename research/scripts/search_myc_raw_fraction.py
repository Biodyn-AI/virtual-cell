"""Reproduce a registered McLean spectrum search from one original RAW fraction."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

FROZEN = {
    "reader": "867095af5e4a72471e17ef7ec37a5ae7f7224b07642c95deba6026fd939c1414",
    "comet": "ad93b4cf60c2ed7afc2f41b8a3a05567c3938d999f17deb7b3676bc1fa91e7ed",
    "params": "adc447cef4336264241008970d6fd161a94e5a306e72969845dfe5756b48ef35",
    "database": "9365a60c027ee742b9de84c0bf4496beb47332f7c16e1cbd0216bfedb2dbb863",
}


def checksum(file):
    with file.open("rb") as source:
        digest = hashlib.sha256()
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def relocate_database(template, database):
    relocated, count = re.subn(
        r"^database_name\s*=.*$", lambda _: f"database_name = {database}", template, flags=re.MULTILINE
    )
    if count != 1:
        raise ValueError("Expected a single search database")
    return relocated


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("raw", type=Path)
    cli.add_argument("output_root", type=Path)
    cli.add_argument("--metadata", required=True, type=Path)
    cli.add_argument(
        "--panel", type=Path, help="Use separately registered precursor windows and identifications"
    )
    for field in FROZEN:
        cli.add_argument("--" + field, type=Path, required=True)
    args = cli.parse_args()
    raw = args.raw.resolve()
    fraction = int(re.fullmatch(r"241211_IP_Heiser_Prot(\d+)\.raw", raw.name).group(1))
    metadata = args.metadata.resolve()
    inventory = json.loads((metadata / "ftp-inventory.json").read_bytes())
    expected_size = next(int(file["size"]) for file in inventory["raw"] if file["name"] == raw.name)
    prefix = gzip.decompress((metadata / "raw-prefixes" / (raw.name + ".head-768KiB.gz")).read_bytes())
    with raw.open("rb") as source:
        if raw.stat().st_size != expected_size or source.read(len(prefix)) != prefix:
            raise ValueError("Original RAW size or archived prefix differs")
    raw_digest = checksum(raw)
    for field, expected in FROZEN.items():
        if checksum(getattr(args, field)) != expected:
            raise ValueError(f"Unexpected {field} binary or input digest")
    final = args.output_root.resolve() / f"fraction{fraction}"
    if final.exists():
        raise FileExistsError(final)
    stage = final.with_name(final.name + ".building")
    stage.mkdir()
    scripts = Path(__file__).resolve().parent
    panel_args = ["--panel", str(args.panel.resolve())] if args.panel else []
    with (stage / "converter.log").open("w") as log, (stage / "extract.log").open("w") as extracted:
        with subprocess.Popen(
            [str(args.reader.resolve()), "-i=" + str(raw), "-f=1", "-s"], stdout=subprocess.PIPE, stderr=log
        ) as reader:
            try:
                subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        str(scripts / "extract_myc_raw_spectra.py"),
                        str(fraction),
                        str(stage),
                        *panel_args,
                    ],
                    stdin=reader.stdout,
                    stdout=extracted,
                    check=True,
                )
            finally:
                reader.stdout.close()
            if reader.wait():
                raise RuntimeError("Thermo RAW conversion failed")
    params = stage / "comet.params"
    params.write_text(relocate_database(args.params.read_text(), args.database.resolve()))
    with (stage / "comet.log").open("w") as log:
        subprocess.run(
            [str(args.comet.resolve()), "-P" + str(params), str(stage / "selected.mgf")],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    subprocess.run(
        [
            sys.executable,
            "-B",
            str(scripts / "score_myc_raw_spectra.py"),
            str(stage),
            str(stage / "score.json"),
            *panel_args,
        ],
        check=True,
    )
    counts = json.loads((stage / "scan-counts.json").read_bytes())
    retained = {
        name: checksum(stage / name)
        for name in (
            "selected.mgf",
            "reporter-scans.jsonl.gz",
            "selected.txt",
            "scan-counts.json",
            "score.json",
        )
    }
    receipt = dict(
        accession="MSV000098762",
        fraction=fraction,
        name=raw.name,
        size=expected_size,
        sha256=raw_digest,
        prefix_sha256=hashlib.sha256(prefix).hexdigest(),
        source_url="https://massive.ucsd.edu/ProteoSAFe/DownloadResultFile?file=f.MSV000098762/raw/"
        + raw.name,
        selected_scans=counts["selected"],
        scan_count=sum(counts.get(f"MS{i}", 0) for i in (1, 2, 3)),
        retained=retained,
        frozen_inputs=FROZEN,
    )
    if args.panel:
        receipt["peptide_panel_sha256"] = checksum(args.panel)
    (stage / "source.json").write_text(json.dumps(receipt, indent=2) + "\n")
    stage.rename(final)
    print(json.dumps({"fraction": fraction, "raw_sha256": raw_digest, "selected": counts["selected"]}))


if __name__ == "__main__":
    main()
