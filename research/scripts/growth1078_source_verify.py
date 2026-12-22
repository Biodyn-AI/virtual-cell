"""1078. Recalculate every native-unit contrast from original matrix quadrants."""
import json
from pathlib import Path
import sys
import numpy as np
from scripts.growth1078_train import checked,lock,write,SOURCE

SCORES = '1d71d774f899d85fc2b879ba357afad124f4f9df0b8b890cf15ed8173642b578'


def reconstruct(parts):
    # Keep one copy of each physical position, avoiding overlap entirely.
    return np.block([[parts[:,2*i+j].reshape(-1,3,3)[:,i:i+2,j:j+2]
                      for j in (0,1)] for i in (0,1)])


def verify(root):
    folder = root/'source_check'
    scores = json.loads(checked(folder/'summary.json',SCORES).read_text())
    issued = json.loads(checked(folder/'issued.json',scores['issue']).read_text())
    lock(root,'source_check',issued['lock'])
    receipt = json.loads(checked(root/'source.json',SOURCE).read_text())
    with np.load(checked(root/'merck.npz',receipt['output'])) as f:
        ids = f['groups']
        hold = set(sorted({tuple(k[2:]) for k in ids if k[0]!='3'})[::5])
        ix = [i for i,k in enumerate(ids) if k[0]!='3' and tuple(k[2:]) in hold]
        truth = f['profiles'][ix,:,6:]
    with np.load(checked(folder/'surfaces.npz',issued['digest'])) as f:
        pred = f['values']
    with np.load(checked(folder/'audit.npz',scores['digest'])) as f:
        pair,line = f['pair'],f['line']
        np.testing.assert_array_equal(pair,np.unique(ids[ix,2:],axis=0,return_inverse=True)[1])
        np.testing.assert_array_equal(line,np.unique(ids[ix,1],return_inverse=True)[1])
        assert len(set(zip(pair,line)))==len(ix)==117*39
        gaps = {}
        for k,name in enumerate(issued['assays']):
            errors = abs(pred[k]-reconstruct(truth[:,:,:,k])).mean((2,3))
            cost = np.empty((3,117,39))
            cost[:,pair,line] = errors
            base = cost.mean((1,2))
            cuts = np.vstack([base,((base[:,None]*117-cost.mean(2))/116).T,
                              ((base[:,None]*39-cost.mean(1))/38).T])
            rng = np.random.default_rng(1078)
            samples = []
            for _ in range(128):
                a = rng.multinomial(117,[1/117]*117,256)
                b = rng.multinomial(39,[1/39]*39,256)
                samples.append(np.einsum('ip,ij,pjk->ik',a,b,cost.transpose(1,2,0))/(117*39))
            table = np.vstack([cuts,*samples])
            gap = float(abs(table-f[name]).max())
            assert gap<1.e-12
            gaps[name] = gap
            report = scores['reports'][name]
            for j,arm in enumerate(issued['arms']):
                np.testing.assert_allclose(base[j],report['mae'][arm],atol=1.e-13,rtol=0.)
                if j==0:
                    continue
                contrast = table[:,j]-table[:,0]
                row = report['margins'][arm]
                assert row['negative']==int((contrast[1:157]<=0).sum())
                np.testing.assert_allclose([row['gain'],row['worst_deletion']],
                                           [contrast[0],contrast[1:157].min()],atol=1.e-13,rtol=0.)
                for level,bounds in row['ci'].items():
                    tail = 50*(1.-float(level))
                    np.testing.assert_allclose(bounds,np.percentile(contrast[157:],[tail,100-tail]),
                                               atol=1.e-13,rtol=0.)
    write(folder/'verification.json',dict(study=1078,scores=SCORES,max_gap=gaps))


if __name__=='__main__':
    verify(Path(sys.argv[1]))
