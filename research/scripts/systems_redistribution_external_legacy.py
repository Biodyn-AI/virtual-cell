"""An isolated two-rotation counterpart to the locked three-rotation 792 worker."""
from pathlib import Path
import sys
import numpy as np

from scripts import systems_regional as regional
from scripts import systems_serum_test as old
from scripts import systems_three_rotations as source


def duplicate(dest,axis,raw,q):
    # The historical 792 launcher validates the environment and all reference files.
    # This branch preserves the 770 sequence of refits for a two-replicate experiment.
    if not sys.flags.isolated or old.REPO.name!='snapshot' or raw.shape!=(len(axis),2,2,2):
        raise ValueError('Require isolated two-rotation panel')
    prior,extended,external = old.features(axis)
    ref = old.roster.reference()
    chrom = prior['chromosome']
    np.testing.assert_array_equal(chrom,np.asarray(ref.chromosome)[axis])
    groups = old.split.split_axis(chrom)
    earlier = dest/'earlier'
    dest.mkdir()
    earlier.mkdir()
    shape = (len(axis),2)
    estimates = {}
    old.append(estimates,{k:np.broadcast_to(v[:,None],shape) for k,v in external.items()},shape)
    for driver,predictors in ((old.baselines,prior),(old.posterior,extended)):
        for mode in driver.MODES:
            values = driver.run_mode(raw,groups,q,predictors,mode,earlier/mode,old.normal_pressure)
            old.append(estimates,values,shape)
            print(dest.name,mode,len(estimates),flush=True)
    old.families(list(estimates))
    with (earlier/'forecasts.npz').open('xb') as f:
        np.savez_compressed(f,common=axis,chromosome=chrom,groups=groups,
                            labels=list(estimates),predictions=np.stack(list(estimates.values())))
    del estimates
    attrs = regional.attributes(axis,np.asarray(ref.genes))
    regional.predict(raw,axis,chrom,prior['blocks']['source'],attrs,q,earlier,dest)
    return old.write(dest/'issued.json',dict(study=812,lock=source.sha(old.REPO.parent/'lock.json'),
                     q=q,methods=old.methods()+regional.EXTRA,files=old.inventory(dest)))


if __name__=='__main__':
    filename,pin,q,home = sys.argv[1:]
    path = Path(filename)
    if source.sha(path)!=pin:
        raise ValueError('Different input')
    with np.load(path) as f:
        axis,raw = f['common'],f['raw']
    issue = duplicate if raw.shape[-1]==2 else source.forecast
    print('Baseline',issue(Path(home),axis,raw,float(q)),flush=True)
