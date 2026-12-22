"""Reproduce the Rakshit continuous-arrest validation and its independent graphical audit."""
import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("raw","lo_svg","previous_results","reference_results"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--scratch",type=Path)
    a=parser.parse_args()
    scripts=Path(__file__).resolve().parent
    def run(script,*args):
        subprocess.run([sys.executable,str(scripts/"run_python.py"),"-B",str(scripts/script),*map(str,args)],
                       check=True)
    with TemporaryDirectory(dir=a.scratch) as tmp:
        folder=Path(tmp)
        def path(suffix):
            return folder/f"fate_arrest_external_{suffix}.json.gz"
        main="fate_arrest_external.py"
        checksum="6947734bd4882379b1aa0ff41171a21bffbb1d1f70f66a54c2fc934dc38658bb"
        run(main,"prefix",path("prefix"),"--raw",a.raw)
        run(main,"freeze",path("frozen"),"--early",path("prefix"),"--previous",a.previous_results,"--lo-svg",a.lo_svg)
        run(main,"score",path("scores"),"--early",path("prefix"),"--frozen",path("frozen"),"--raw",a.raw,
            "--checksum",checksum)
        annotations=a.reference_results/"fate_arrest_external_figure_audit.json"
        run("fate_arrest_external_review.py",folder,annotations,a.raw/"rakshit_author.pdf",path("audited_scores"))
        for file in folder.iterdir():
            if file.read_bytes()!=(a.reference_results/file.name).read_bytes():
                raise ValueError(f"Different reference product: {file.name}")
        print("Reproduced the prefix, frozen forecasts, original pixel scores and audited scores byte for byte.")
