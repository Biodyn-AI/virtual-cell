"""Check coverage of the unopened lifetime roster against the Enuka supplement's reported linear rows."""
import argparse
from collections import defaultdict
from pathlib import Path
import re

from score_flat90_transfer import RESULTS, read_json, require, save, sha

FREEZE=RESULTS/"enuka_linear_rna_forecast.json.gz"
ROW=re.compile(r"^\s*([A-Z0-9-]+)-(chr[0-9XY]+:\d+-\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$",re.M)


def linear_rows(layout):
    rows=defaultdict(list)
    for symbol,locus,_circ,_circ_se,linear,linear_se in ROW.findall(layout):
        rows[symbol].append(dict(locus=locus,mean_minutes=float(linear),se_minutes=float(linear_se)))
    return dict(rows)


def review(pdf,layout):
    require(sha(pdf)=="11b3a18dda5adb64edfdd380c8bbd57f86978d63a3315313d727f3c2c32d8c4d","Wrong supplement")
    require(sha(FREEZE)=="9d0aeb6db7a450b91e3d31d9565295815dc812c3282c42c59947bb8b1e4bfa0c","Wrong lifetime forecasts")
    contents=layout.read_text()
    require("Presented are the average and standard error of half-lives obtained from the 60 and 120 min" in contents,
            "Different labeling summary or missing units")
    rows=linear_rows(contents)
    require(sum(len(v) for v in rows.values())==60,"Incomplete source table")
    frozen=read_json(FREEZE)
    matched={g:sorted(set(v["accepted"])&set(rows)) for g,v in frozen["genes"].items()}
    overlap={g:n for g,n in matched.items() if n}
    return dict(forecast_sha256=sha(FREEZE),supplement_sha256=sha(pdf),layout_sha256=sha(layout),
        published_linear_genes=sorted(rows),matched_aliases=overlap,edited_overlap=[g for g in overlap if frozen["genes"][g]["edited"]],
        persistent_overlap=[g for g in overlap if g in frozen["persistent"]],per_duration_values_available=False,
        explanatory_note="The authors published one mean and standard error across durations for each linear gene. The registered time-specific MAE is unavailable.")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pdf",type=Path)
    cli.add_argument("layout",type=Path)
    args=cli.parse_args()
    save(RESULTS/"enuka_linear_rna_coverage.json",review(args.pdf,args.layout))
