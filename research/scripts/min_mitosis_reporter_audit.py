"""Compare labeled CDK2 source traces to the contemporaneous raw-channel ratio at forecast times."""
import argparse
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from lineage_clock import load, save
from min_mitosis_source import FRAMES_PER_HOUR, cdk2_at


def audit(movie,ledger):
    tracks=loadmat(movie,squeeze_me=True,struct_as_record=False,variable_names=["cells"])["cells"]
    checked,unavailable,mismatch=0,0,0
    worst=0.
    for row in ledger["rows"]:
        cell=tracks[int(row["id"].rsplit("/",1)[1])-1]
        end=row["birth"]+row["age"]*FRAMES_PER_HOUR
        source=cell.raw[max(row["birth"]-1,end-5):end]
        # These two channels give the authors' stored C/N trace. Restrict the
        # input to the previous hour and check equivalence at actual forecasts.
        with np.errstate(divide="ignore",invalid="ignore"):
            ratio=source[:,12]/source[:,10]
        measured=cdk2_at(ratio,1,len(ratio))
        reported=row["cdk2"]
        if measured is None or reported is None:
            unavailable+=1
            mismatch+=int(measured!=reported)
            continue
        checked+=1
        error=abs(measured-reported)
        worst=max(worst,error)
        mismatch+=int(not np.isclose(measured,reported,rtol=1.e-8,atol=1.e-8))
    return {"checked":checked,"either_missing":unavailable,"mismatched":mismatch,"maximum_absolute_error":worst}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("movies","ledgers","output"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    members=sorted(a.movies.glob("cellinfo_*.mat"))
    if len(members)!=8:
        raise ValueError("Expected eight original movies")
    save(a.output,{m.stem:audit(m,load(a.ledgers/(m.stem+".json.gz"))) for m in members})
