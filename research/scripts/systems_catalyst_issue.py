"""Study 674. Freeze estimates on every canonical site, independent of the receiving assays."""
from pathlib import Path
import json
import sys
import numpy as np

from scripts import systems_site_kinetics_issue as parent
from scripts.systems_promoters_issue import digest, REPO, inventory, resources
from vhcell.systems_site_kinetics import outputs, Circuit
from vhcell.systems_catalyst import forecasts, TIME, SOURCE, SAMPLE

PLAN = 'fc4caf93f2015f4f2a35573f962fcdd3e8f5520d8bfeeb6e8b4ede86802af100'
BOUNDARY = 'cdf0e5ca3f1da2de9d129103f79baad929c935638d6796f68e797a5e1af44a8d'
PARENT = '51f18f3a97e281118a980380f91bd6c3745cd1da076c54ed774ad6007bf2fee8'
KEYS = ('accession','residue','position','substrate_gene')
CODE = ('scripts/systems_catalyst_issue.py','src/vhcell/systems_catalyst.py',
        'scripts/systems_site_kinetics_issue.py','src/vhcell/systems_site_kinetics.py',
        'tests/test_systems_catalyst_issue.py','tests/test_systems_catalyst.py')


def checked(prior,graph):
    y = prior['log2fc']
    if (any(not np.array_equal(prior[k],graph[k]) for k in KEYS)
            or not np.array_equal(prior['minutes'],SOURCE)
            or y.shape!=(len(SOURCE),len(graph['accession'])) or np.isinf(y).any()
            or not np.array_equal(prior['valid'],np.isfinite(y))
            or not np.array_equal(prior['complete'],np.isfinite(y).all(0))
            or np.isfinite(y).any(0).sum()<50 or np.isfinite(y).any(1).sum()<3):
        raise ValueError('Prior axis or support')
    return y


def extend(z):
    return np.concatenate([z,z[-1:]],axis=0)


def issue(dest,atlas,graph_root,classes,drivers,prior,old,pin):
    roots = dict(atlas=atlas,graph=graph_root,classes=classes)
    required = [(atlas/'issued',('metadata.npz','signaling.npz')),(graph_root/'issued',('graph.npz',)),
        (classes/'issued',('classes.npz',)),(prior/'issued',('prior.npz',)),(old/'issued',('Feng.npz',)),
        (drivers/'Feng',('tight.npz',)),(drivers/'Feng_zero',('tight.npz',))]
    allowed = [root/name for root,names in required for name in ('issued.json',*names)]
    out = dest/'issued'
    allowed.extend(out/key for key in ('issued.json','Feng.npz','latent.npz'))
    sys.addaudithook(parent.audit(allowed))
    if (digest(REPO/'docs/repeat_systems_catalyst_plan.md')!=PLAN
            or digest(REPO/'docs/repeat_systems_catalyst_boundary.md')!=BOUNDARY):
        raise ValueError('Different forecast plan')
    codes = {k:digest(REPO/k) for k in CODE}
    graph,cls,signal = parent.inputs(roots)
    path = inventory(prior/'issued',pin,['prior.npz'])['prior.npz']
    with np.load(path) as f:
        y = checked(f,graph)
    previous = inventory(old/'issued',PARENT,['Feng.npz'])['Feng.npz']
    receipt = json.loads((old/'issued/issued.json').read_bytes())
    if (any(receipt['code'][k]!=codes[k] for k in receipt['code'].keys()&codes.keys())
        or receipt['graph']!=parent.GRAPH or receipt['classes']!=parent.CLASSES):
        raise ValueError('Historical forecast mismatch')
    forced,labels = parent.mapped(graph['nodes'],parent.LABELS)
    def driver(name,contrast):
        path = inventory(drivers/name,receipt['programs'][name],['tight.npz'])['tight.npz']
        with np.load(path) as f:
            return parent.channel(f,contrast,labels)
    print('Replaying sites with new clocks',flush=True)
    old_bank,_,stats = outputs(graph,cls,signal,forced,driver('Feng','own'),driver('Feng_zero','own'),
        driver('Feng','matched'),TIME[:-1],forced[:2],forced[2:4],lambda _:resources())
    with np.load(previous) as f:
        if list(f['names'])!=list(old_bank) or any(not np.array_equal(f[k],graph[k]) for k in KEYS[:3]):
            raise ValueError('Changed controls')
        idx = np.searchsorted(TIME,f['minutes'])
        np.testing.assert_array_equal(TIME[idx],f['minutes'])
        replay = np.stack(list(old_bank.values()))[:,idx,:]
        stats['replay'] = float(abs(replay-f['predictions']).max())
        np.testing.assert_allclose(replay,f['predictions'],atol=1.e-12,rtol=0.)
    net = Circuit(graph,cls,signal,forced,'balance')
    print('Source fit',int(np.isfinite(y).sum()),'observations',flush=True)
    bank,components,enzymes,runs = forecasts(y,graph['substrate_gene'],graph['residue'],
        net.writers,net.erasers,extend(old_bank['balance']),extend(old_bank['alternate_medium']),resources)
    if len(bank)!=26 or len(old_bank)!=36 or bank.keys()&old_bank.keys():
        raise ValueError('Label mismatch')
    idx = np.searchsorted(TIME,SAMPLE)
    matrix = np.stack([z[idx] for z in (*bank.values(),*old_bank.values())])
    if not np.isfinite(matrix).all() or matrix[:,0].any() or matrix.shape!=(62,6,4937):
        raise ArithmeticError('Incomplete prediction')
    support = np.isfinite(y).any(0)
    out.mkdir()
    with (out/'Feng.npz').open('xb') as f:
        np.savez_compressed(f,names=[*bank,*old_bank],predictions=matrix,minutes=SAMPLE,
             source_support=support,**{k:graph[k] for k in KEYS})
    with (out/'latent.npz').open('xb') as f:
        np.savez_compressed(f,minutes=TIME,nodes=graph['nodes'],activity=enzymes,
            base=bank['mixed_native'],estimate=bank['catalyst'],**components)
    if any(digest(REPO/k)!=v for k,v in codes.items()):
        raise ValueError('Changed code')
    record = dict(study=674,nominee='catalyst',parent=PARENT,prior=pin,plan=PLAN,boundary=BOUNDARY,
        graph=parent.GRAPH,classes=parent.CLASSES,code=codes,methods=[*bank,*old_bank],
        source_sites=int(support.sum()),source_records=int(np.isfinite(y).sum()),checks=stats,
        runs=runs,files={k:digest(out/k) for k in ('Feng.npz','latent.npz')})
    with (out/'issued.json').open('x') as f:
        print(json.dumps(record,indent=2,allow_nan=False),file=f)
    print(runs['catalyst'],runs['precision'],flush=True)
    print(digest(out/'issued.json'))


if __name__=='__main__':
    issue(*map(Path,sys.argv[1:8]),sys.argv[8])
