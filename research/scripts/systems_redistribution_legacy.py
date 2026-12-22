"""Run in the study 792 interpreter with its verified historical source tree."""
from pathlib import Path
import sys
import numpy as np
from scripts import systems_three_rotations as source

if __name__=='__main__':
    measurements,pin,offset,destination = sys.argv[1:]
    path = Path(measurements)
    if source.sha(path)!=pin:
        raise ValueError('Changed measurement packet')
    with np.load(path) as packet:
        code = source.forecast(destination,packet['common'],packet['raw'],float(offset))
    print('Baseline',code,flush=True)
