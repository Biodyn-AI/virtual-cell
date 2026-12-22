"""Reconstruct the two mammary field challenges and the external HeLa test from original annotations."""
import argparse
import json
from pathlib import Path

import lfct_spatial_continuous
import lfct_spatial_day4_score
import lfct_spatial_model
import lfct_spatial_score
import lfct_spatial_transfer
from lineage_clock import save


def replay(raw, ctc, results, output):
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose an empty scratch directory")
    output.mkdir(parents=True,exist_ok=True)
    def write(name,payload):
        path = output/f"lfct_spatial_{name}.json.gz"
        save(path,payload)
        if lfct_spatial_model.digest(path) != lfct_spatial_model.digest(results/"lfct_spatial"/path.name):
            raise ValueError("Reconstructed file differs: "+path.name)
        return path

    day3 = write("frozen",lfct_spatial_model.freeze(raw,results))
    write("scores",lfct_spatial_score.score(raw,results,day3,lfct_spatial_model.digest(day3)))
    day4 = write("day4_frozen",lfct_spatial_continuous.freeze(raw,results))
    write("day4_scores",lfct_spatial_day4_score.score(raw,results,day4,lfct_spatial_model.digest(day4)))
    observations = write("ctc_measurements",lfct_spatial_transfer.extract(ctc))
    write("ctc_scores",lfct_spatial_transfer.score(observations,day4))
    return {p.name:lfct_spatial_model.digest(p) for p in sorted(output.iterdir())}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lfct_raw",type=Path)
    parser.add_argument("ctc_archive",help="Fluo-N2DL-HeLa.zip or '-' to stream it")
    parser.add_argument("results",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    print(json.dumps(replay(args.lfct_raw,args.ctc_archive,args.results,args.output),indent=2))
