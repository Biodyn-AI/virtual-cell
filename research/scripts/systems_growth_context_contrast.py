"""Descriptive on-versus-off contrasts after the registered 885 score, using saved draws only."""
import hashlib
import json
from pathlib import Path
import numpy as np

OUT = Path('/Volumes/EXTERNAL_USB/Code/virtual-human-cell/analyses/2026-12-19-systems-growth-context')
PIN = 'ac4427122551d211083f62fec91cd9a4612d3380f694c14e2445b933a0a8da04'


def contrast(z,on,off):
    labels = z['names'].tolist()
    a,b = (z['groups'].tolist().index(k) for k in (on,off))
    first = z['winners'].shape[1]
    assert min(a,b)>=first
    x,y = (float(z['mae'][labels.index(k)]) for k in (on,off))
    delta = z['gains'][:,b]-z['gains'][:,a]
    np.testing.assert_allclose(delta[0],y-x,atol=1.e-10,rtol=0.)
    long = z['fixed_draws'][:,b-first]-z['fixed_draws'][:,a-first]
    n = len(z['omissions'])
    return dict(on=x,off=y,gain=y-x,attempted_valid=len(long),
                interval97_5=np.percentile(long,[1.25,98.75]).tolist(),
                short_interval97_5=np.percentile(delta[n:],[1.25,98.75]).tolist(),
                omissions=n-1,positive_omissions=int((delta[1:n]>0).sum()))


def main():
    folder = OUT/'scores'
    summary = (folder/'summary.json').read_bytes()
    assert __debug__ and hashlib.sha256(summary).hexdigest()==PIN
    checks = {}
    for key,pin in json.loads(summary)['files'].items():
        file = folder/key
        assert hashlib.sha256(file.read_bytes()).hexdigest()==pin
        with np.load(file) as z:
            checks[file.stem] = dict(neural=contrast(z,'on885','off885'),
                                     booster=contrast(z,'tree885','blind_tree885'),
                                     masking=contrast(z,'on885','direct885'))
    report = dict(study=885,post_hoc=True,scores=PIN,panels=checks)
    with (OUT/'contrasts.json').open('x') as out:
        json.dump(report,out,indent=2,allow_nan=False)
        out.write('\n')


if __name__=='__main__':
    main()
