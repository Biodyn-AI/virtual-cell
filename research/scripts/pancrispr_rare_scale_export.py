"""Export the target-scale comparator independently of any effect prediction method."""
import argparse
import json
from pathlib import Path
import shutil
import tarfile
import tempfile
import numpy as np
import pandas as pd
from organoid_trplet import digest
from pancrispr_rare_head import STUDY,PRIMARY,SECOND
from rank_pancrispr_rare_effects import rank


def export(root):
    a=root/'analyses'
    study=a/STUDY
    directory=study/'portable_scale'
    directory.mkdir(exist_ok=True)
    libs=['Avana','Humagne-CD']
    sd=[]
    for lib in libs:
        with np.load(study/('library_'+lib+'.npz')) as b:
            sd.append(b['sd'])
    with np.load(study/'historical.npz') as b:
        np.savez_compressed(directory/'scales.npz',genes=b['genes'],libraries=libs,sd=np.array(sd,dtype='f4'),prevalence=b['prevalence'])
    shutil.copyfile(Path(__file__).with_name('rank_pancrispr_rare_effects.py'),directory/'rank.py')
    (directory/'README.md').write_text("""# Rank predicted knockout effects by standardized distance from depletion

Run `python rank.py scales.npz effects.npz out.npz --cap .1` with Python and NumPy.
The input needs unique Entrez target `genes`, unique sample `ids`, a sample-by-gene
`effects` matrix of continuous Chronos-scale model predictions and a per-sample `library`
vector using Avana or Humagne-CD. The ranker accepts reordered genes and additional targets.
It returns `priority` scores and `top100`, using only genes depleted in at most 10% of historical
patients. A higher score means a higher nomination priority; the score is a standardized distance
from the −0.5 depletion threshold. The 25% and 50% prevalence caps are also supported.
""")
    archive=directory/'l200_rare_threshold_ranker.tar.gz'
    with tarfile.open(archive,'w:gz') as f:
        for name in ('scales.npz','rank.py','README.md'):
            f.add(directory/name,arcname=name)
    checks=0
    with tempfile.TemporaryDirectory() as work:
        with tarfile.open(archive,'r:gz') as f:
            f.extractall(work,filter='data')
        with np.load(Path(work)/'scales.npz') as params:
            for cohort,tag in [(PRIMARY,'primary'),(SECOND,'second')]:
                folder=a/cohort
                with np.load(folder/'global_forecasts.npz') as old,np.load(study/(tag+'.npz')) as new:
                    np.testing.assert_array_equal(params['genes'],old['genes'])
                    chosen='control_pooled' if tag=='primary' else 'control_fitted'
                    effects=old['forecasts'][list(old['methods']).index(chosen)]
                    libs=pd.read_csv(folder/'roster.csv').set_index('ScreenID').loc[new['ids']].Library.to_numpy(str)
                    for cap in (.1,.25,.5):
                        query=dict(genes=old['genes'][::-1],effects=effects[:,::-1],ids=old['ids'],library=libs)
                        scores,nominations=rank(params,query,cap)
                        reference=(-.5-effects)/new['sd']
                        np.testing.assert_array_equal(reference,scores)
                        keep=new['prevalence']<=cap
                        expected=new['genes'][keep][np.argsort(-reference[:,keep],axis=1,kind='stable')[:,:100]]
                        np.testing.assert_array_equal(expected,nominations)
                        checks+=nominations.size
    receipt=dict(bytes=archive.stat().st_size,sha256=digest(archive),nomination_checks=checks,targets=len(sd[0]))
    (directory/'verification.json').write_text(json.dumps(receipt,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    export(parser.parse_args().root)
