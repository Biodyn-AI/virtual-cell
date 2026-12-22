"""Train each 714 predictor in a fresh process with a strict assay read allowance."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from scripts import systems_protein_transfer_inputs as programs
from scripts import systems_ribosome_transit_issue as physical
from scripts.systems_cell_issue import REPO, digest
from scripts.systems_promoters_score import normal_pressure
from scripts.systems_setpoint_issue import network
from vhcell.systems_protein_kernel import GeneView, MODES, departures, fit
from vhcell.systems_ribosome_transit import MODES as TRANSIT

PLAN = '3ad89ad270ffe8379a8ad1f7d8dab4cb456e950cda64426b56e84c29e5508ff5'
PRIOR = '95ce83ff398835300824fa655fa3c0e0ae7c4e83c7d1bd29b6ddcea654aa9c4c'
FOLDS = 'c444526c3b183a4cb3f79b3237479adca0aeadb3aba910076cce03bb0189c9fd'
ROSTER = '2026-12-18-systems-protein-transfer-inputs'
BIO = '2026-12-18-systems-ribosome-transit/issued'
SITES = tuple(programs.SITES)
CODE = ('scripts/systems_protein_transfer_inputs.py','scripts/systems_protein_kernel_issue.py',
        'scripts/systems_setpoint_issue.py','scripts/systems_ribosome_transit_issue.py',
        'src/vhcell/systems_protein_kernel.py','src/vhcell/systems_ribosome_transit.py')
LABELS = (*MODES,'ridge_all','tree_all')


def inputs(root):
    paths = {site:root/BIO/(site+'.npz') for site in SITES}
    for site in SITES:
        paths[site+'_report'] = root/'2026-12-18-systems-reliability'/'predict'/site/'issued.json'
    for k,(_,name) in physical.SOURCES.items():
        paths[name] = root/('2026-12-18-systems-'+k)/'issued'/name
    return paths


def readable(root,held):
    paths = programs.permitted_paths(root/ROSTER,held)|set(inputs(root).values())
    paths.add(root/BIO/'issued.json')
    for name in ('issued.json','metadata.npz','transcription.npz','pathways.npz','gpr.npz'):
        paths.add(root/'2026-12-18-systems-atlas/issued'/name)
    return {p.resolve() for p in paths}


def guard(root,allowed,output):
    consumed = set()
    def check(event,args):
        if event=='socket.connect' or (event=='subprocess.Popen' and
                args[1]!=['sysctl','-n','kern.memorystatus_vm_pressure_level']):
            raise PermissionError('Unexpected external call')
        if event!='open' or not isinstance(args[0],(bytes,str)):
            return
        path = Path(os.fsdecode(args[0])).resolve()
        if path.is_relative_to(root):
            if path in allowed:
                if args[2]&(os.O_WRONLY|os.O_RDWR):
                    raise PermissionError('Non-read operation')
                consumed.add(str(path.relative_to(root)))
            elif not path.is_relative_to(output):
                raise PermissionError(f'Outside read budget {path}')
    sys.addaudithook(check)
    return consumed


def standardize(raw):
    center = np.nanmedian(raw,axis=0)
    scale = np.nanstd(raw,axis=0)
    z = (raw-center)/np.where(scale>1.e-10,scale,1.)
    return np.nan_to_num(z,nan=0.).clip(-3.,3.)


def annotation(paths):
    with (np.load(paths['architecture.npz']) as ref,np.load(paths['diagnostics.npz']) as ribo,
          np.load(paths['stability.npz']) as decay,np.load(paths['priors.npz']) as turnover):
        genes = ref['genes']
        selected = np.column_stack([np.log2(1.+ref[k]) for k in
            ('mrna_nt','cds_nt','utr5_nt','utr3_nt','exon_n')]+[ref['gc_cds'],ref['gc3'],
            ref['gc_utr5'],ref['gc_utr3'],ref['leader_entropy'],np.log2(ribo['loading']),
            np.log2(turnover['protein_half_min']),np.log2(decay['rna_half_min'])])
    return genes,standardize(selected)


def affiliations(root,genes):
    layers = []
    for matrix in network(root/'2026-12-18-systems-atlas',genes):
        matrix = matrix.astype(float)
        length = np.sqrt(matrix.multiply(matrix).sum(1).A.ravel())
        weights = np.divide(1.,length,out=np.zeros_like(length,dtype=float),where=length>0)
        layers.append(matrix.multiply(weights[:,None]))
    return sparse.hstack(layers,format='csr')


def challengers(x,mask,y,valid):
    """Provide generic supervised controls with the same biological response features."""
    if len(x)!=3 or len(mask)!=2 or len(y)!=2:
        raise ValueError('Two donors, one recipient')
    obs = np.vstack([v[m] for v,m in zip(x[:2],mask,strict=True)])
    target = np.concatenate([v[m] for v,m in zip(y,mask,strict=True)])
    weights = np.concatenate([np.full(m.sum(),len(obs)/2./m.sum()) for m in mask])
    center,scale = obs.mean(0),obs.std(0)
    scale[scale<1.e-7] = 1.
    linear = Ridge(alpha=256.).fit((obs-center)/scale,target,sample_weight=weights)
    tree = HistGradientBoostingRegressor(loss='absolute_error',learning_rate=.07,max_iter=80,
        min_samples_leaf=100,max_leaf_nodes=10,l2_regularization=1.,max_bins=64,
        early_stopping=False,random_state=714).fit(obs,target,sample_weight=weights)
    return dict(ridge_all=np.where(valid,linear.predict((x[2]-center)/scale),0.),
                tree_all=np.where(valid,tree.predict(x[2]),0.))


def issue(dest,held):
    root = dest.parent
    if held not in SITES or digest(dest/'plan.md')!=PLAN:
        raise ValueError('Unregistered program or protocol')
    output = dest/'workers'/held
    output.mkdir(parents=True)
    permitted = readable(root,held)
    consumed = guard(root,permitted,output)
    normal_pressure()
    prior = root/BIO/'issued.json'
    if digest(prior)!=PRIOR:
        raise ValueError('Wrong transit model')
    report = json.loads(prior.read_bytes())
    paths = inputs(root)
    for k,path in paths.items():
        pin = report['files'][k+'.npz'] if k in SITES else report['inputs'][k]
        if digest(path)!=pin:
            raise ValueError('Changed input '+k)
    genes,features = annotation(paths)
    graph = affiliations(root,genes)
    target,training = programs.training_view(root/ROSTER,held,FOLDS)
    views,wide = [],[]
    for name,p in [*training.items(),(held,target)]:
        normal_pressure()
        np.testing.assert_array_equal(p['genes'],genes)
        with np.load(paths[name]) as f:
            np.testing.assert_array_equal(f['valid'],p['valid'])
            np.testing.assert_array_equal(f['genes'],genes)
            np.testing.assert_array_equal(f['names'],TRANSIT)
            transit = f['protein']
        forecasts = dict(zip(p['names'],p['predictions'],strict=True))
        transit_bank = dict(zip(TRANSIT,transit,strict=True))
        # Historical entries may have a similar name. Only these specified
        # physical columns enter the model, with the old bank intact in wide.
        keys = ('transit','no_age','no_competition','no_crowding','recent','constant_protein')
        forecasts.update({k:transit_bank[k] for k in keys})
        weight = json.loads(paths[name+'_report'].read_bytes())['info']['weight']
        view = GeneView(p['rna'],p['valid'],forecasts,weight,p.get('mask'),p.get('y'))
        views.append(view)
        _,shared,context,_ = departures(view,features,'hierarchical')
        wide.append(np.column_stack([p['predictions'].T,transit.T,shared,context,features]))
    outputs,traces = {},{}
    for mode in MODES:
        normal_pressure()
        outputs[mode],traces[mode] = fit(views,features,graph,target['chromosome'],mode)
        print(held,mode,max(traces[mode],default=0.),flush=True)
    normal_pressure()
    outputs.update(challengers(wide,[x.mask for x in views[:2]],[x.y for x in views[:2]],views[2].valid))
    bank = np.stack(list(outputs.values()))
    if (tuple(outputs)!=LABELS or bank.shape!=(len(LABELS),19301) or not np.isfinite(bank).all()
            or bank[:,~target['valid']].any() or consumed!={str(p.relative_to(root)) for p in permitted}):
        raise ValueError('Incomplete training or access budget')
    path = output/(held+'.npz')
    with path.open('xb') as f:
        np.savez_compressed(f,genes=genes,chromosome=target['chromosome'],minutes=[1440],
                            names=np.array(LABELS),valid=target['valid'],predictions=bank)
    packet = dict(study=714,program=held,training=list(training),plan=PLAN,prior=PRIOR,
                  folds=FOLDS,files={path.name:digest(path)},trace=traces,read=sorted(consumed),
                  code={k:digest(REPO/k) for k in CODE},names=LABELS)
    receipt = output/'issued.json'
    receipt.write_text(json.dumps(packet,indent=2,allow_nan=False)+'\n')
    print('Issued',digest(receipt),flush=True)


def collect(dest):
    import shutil
    target = dest/'issued'
    target.mkdir()
    album = dict(study=714,plan=PLAN,prior=PRIOR,folds=FOLDS,nominee=LABELS[0],
                 names=LABELS,workers={},files={},code={k:digest(REPO/k) for k in CODE})
    for site in SITES:
        path = dest/'workers'/site
        doc = json.loads((path/'issued.json').read_bytes())
        key = site+'.npz'
        if (doc['code']!=album['code'] or doc['plan']!=PLAN or doc['prior']!=PRIOR or doc['folds']!=FOLDS
                or set(doc['training'])!=set(SITES)-{site} or doc['program']!=site
                or tuple(doc['names'])!=LABELS or digest(path/key)!=doc['files'][key]):
            raise ValueError('Mixed releases')
        shutil.copyfile(path/key,target/key)
        album['workers'][site] = digest(path/'issued.json')
        album['files'][key] = digest(target/key)
        if album['files'][key]!=doc['files'][key]:
            raise ValueError('Changed estimate')
    receipt = target/'issued.json'
    receipt.write_text(json.dumps(album,indent=2,allow_nan=False)+'\n')
    print('Collected',digest(receipt))


if __name__=='__main__':
    dest = Path(sys.argv[1]).resolve()
    if sys.argv[2]=='collect':
        collect(dest)
    else:
        issue(dest,sys.argv[2])
