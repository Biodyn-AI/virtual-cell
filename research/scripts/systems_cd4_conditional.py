"""914. Change only the 37 input columns derived from the swap classifier."""
from pathlib import Path
import sys
import numpy as np
from scripts import systems_cd4_interaction as rep
from scripts import systems_cd4_adaptation as original
from scripts.systems_cd4_adaptation import previous,inputs,prior,check,projected,SITES

DEP = 'f70c08c39e5a3810e90edf325a8ecff9e9de72a6693daca0652b3f84c053d8e3'
LOCAL = '4b3a667b659adc982ac4f550fef2519f369d54596e0af1ce3519051a81ec16c1'
PINS = ["3afe8ca84009b6a188d97495db52ad35555154c9ee40542cb9254a776240642b","58686cd3e4fcdca82e035164fe8d65879c8d17fa4664150e3640575714b3375e","199fe55a763a48e0b7dd428bc5090c0eca94eca765d789c6fc3f968a7a8873d1"]
NAMES = [name.replace('dependence910','conditional914') for name in original.NAMES]


def replace(rows,ends,summary):
    check(summary.shape==(ends[-1],37) and np.isfinite(summary).all() and
          np.array_equal(np.cumsum([len(r[0]) for r in rows]),ends),'Changed row boundaries')
    return [(*r[:-1],new) for r,new in zip(rows,np.split(summary,ends[:-1]),strict=True)]


def issue(root,index):
    lock = rep.program(root)
    train,test = previous.split(index)
    parts,views = original.assemble(root,LOCAL)
    folder = root.parent/'2026-12-19-systems-cd4-interaction'
    meta = inputs.read(folder/'issued.json',DEP)
    check(meta['lock']==rep.program(folder) and meta['plan']==rep.PLAN,'Unverified replacement')
    for s in SITES:
        record = meta['sites'][s]
        with np.load(inputs.checked(folder/(s+'.npz'),record['file'])) as f:
            _,_,_,ids,ends,_,ref = inputs.cohort(s)
            for key,expected in [('ids',ids),('ends',ends),('ref',ref)]:
                np.testing.assert_equal(f[key],expected)
            parts[s] = replace(parts[s],views[s][1],f['query'])
    source = prior.prior
    metadata = inputs.manifest()
    reader = source.load_module(source.BANK/'read_targets.py',source.READER).read_targets
    targets = {s:previous.outcome(s,train,metadata,reader,views[s][0]) for s in train}
    pred,coef = original.learn(parts,train,test,targets)
    baseline = root.parent/'2026-12-19-systems-cd4-adaptation'
    older = inputs.read(baseline/f'pair{index}.json',PINS[index])
    files = {}
    fit = root/f'weights{index}.npz'
    with fit.open('xb') as f:
        np.savez(f,**coef)
    files[fit.name] = inputs.sha(fit)
    begin = 0
    for s in test:
        ends = views[s][1]
        estimates = projected(pred[begin:begin+ends[-1]],ends)
        begin += ends[-1]
        path = root/(s+'.npz')
        with np.load(inputs.checked(baseline/path.name,older['files'][path.name])) as f:
            np.testing.assert_equal(ends,f['ends'])
            np.testing.assert_allclose(estimates[:,0],f['pred'][:,0],rtol=0.,atol=2.e-12)
        with path.open('xb') as f:
            np.savez(f,ends=ends,pred=estimates,names=NAMES)
        files[path.name] = inputs.sha(path)
    check(begin==len(pred) and lock==rep.program(root) and np.isfinite(pred).all(),'Issue fail')
    note = dict(study=914,plan=rep.PLAN,dependent=DEP,local=LOCAL,lock=lock,
                train=train,test=test,files=files,names=NAMES)
    print(index,inputs.write(root/f'pair{index}.json',note),flush=True)


if __name__=='__main__':
    issue(Path(sys.argv[1]),int(sys.argv[2]))
