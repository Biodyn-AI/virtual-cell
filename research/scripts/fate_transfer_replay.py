"""Rebuild and byte-compare the released fate forecasts and scores in a fresh directory."""
import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


def replay(raw, reference, output):
    scripts = Path(__file__).resolve().parent
    def run(script, *args):
        subprocess.run([sys.executable, str(scripts/"run_python.py"), "-B", str(scripts/script), *map(str,args)],
                       check=True)
    def product(name):
        return output/f"fate_transfer_{name}.json.gz"
    donor, lo, svg = (raw/name for name in ("paul_cdk2.xlsx","lo_fig3.xlsx","lo_p5.svg"))
    clock_sha = "405b5a516ef5bc35a4cedc4a1f932678bffae7c88d63cc961de231af97d5f2d8"
    continuous_sha = "fce84c5f412761ef75c9793c22cdd73913b544aac042528d44030cb3fc6c2794"
    resupply_sha = "3c0c5663eb4f2e4bca8087b392e7b12582efc67d34624b776c16d8459fcbbc56"
    cdk = "fate_transfer_cdk2.py"
    run(cdk,"prefix",lo,product("prefix"))
    run(cdk,"freeze",donor,product("frozen"),"--prefix",product("prefix"))
    run(cdk,"score",lo,product("scores"),"--locked",product("frozen"),"--checksum",clock_sha)
    run("fate_transfer_predict.py","calibrate",donor,product("prefix"),product("clock"))
    continuous = "fate_transfer_counts.py"
    run(continuous,"prefix",product("count_prefix"),"--svg",svg)
    run(continuous,"freeze",product("count_frozen"),"--early",product("count_prefix"),"--states",product("prefix"),
        "--clock",product("clock"))
    run(continuous,"score",product("count_scores"),"--early",product("count_prefix"),"--svg",svg,
        "--locked",product("count_frozen"),"--checksum",continuous_sha)
    resupply = "fate_transfer_resupply.py"
    run(resupply,"prefix",product("resupply_prefix"),"--svg",svg,"--reporter",lo)
    run(resupply,"freeze",product("resupply_frozen"),"--early",product("resupply_prefix"))
    run(resupply,"score",product("resupply_scores"),"--svg",svg,"--early",product("resupply_prefix"),
        "--locked",product("resupply_frozen"),"--checksum",resupply_sha)
    run("review_fate_transfer.py",output,product("review"))
    documents = sorted(output.glob("fate_transfer_*.json.gz"))
    if len(documents) != 11 or any(p.read_bytes() != (reference/p.name).read_bytes() for p in documents):
        raise ValueError("Reconstructed release differs from the designated reference")
    print(f"Reproduced all {len(documents)} compressed forecast, calibration and scoring files byte for byte.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory() as fresh:
        replay(args.raw.resolve(),args.reference.resolve(),Path(fresh))
