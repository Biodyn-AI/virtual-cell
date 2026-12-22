"""Extract the original 2025 podium's published aggregate scores from Arc's archived page."""
import argparse
import json
from pathlib import Path
import re


def podium(html):
    entries={}
    # The public Next.js page serializes the fully visible leaderboard as a flight payload.
    content=html.replace(r'\"','"')
    for match in re.finditer(r'"(finalEntries|generalistEntries)":\[',content):
        rows,_=json.JSONDecoder().raw_decode(content[match.end()-1:])
        fields=("rank","teamName","modelName","scoreAvg","deScore","pertScore","maeScore",
                "pearsonDelta","deSpearmanLfcSig","prAuc")
        winners=[{key:r.get(key) for key in fields} for r in rows if r.get("teamName") in
                 ("BM_xTVC","XLearning Lab","Outlier")]
        if len(winners)!=3:raise ValueError("The official podium does not match 2025")
        entries[match.group(1)]=winners
    if len(entries)!=2 or [r["rank"] for r in entries["finalEntries"]]!=[1,2,3]:
        raise ValueError("Missing or changed 2025 leaderboard layout")
    return entries


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("source",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();a.out.write_text(json.dumps(podium(a.source.read_text()),sort_keys=True,indent=2)+"\n")
