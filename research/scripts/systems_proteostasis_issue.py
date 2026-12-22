"""Issue a response-free whole-catalog simulation and record support and numerical checks."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from scipy import sparse

from scripts.systems_cell_issue import REPO, digest
from scripts.systems_cell_bridge import ISSUE
from vhcell.systems_cell import CLOCKS
from vhcell.systems_proteostasis import Circuit, MODES, simulate

PLAN = '05d5c994b9386c2b0023da6cc801c9b0d1e3d21b51e3fc5fd8a47a1ff00d6628'
ATLAS = '76e14ddd6fca9a825ed1c05b23a8cd18686de99632b64228cc871156573efd62'
FILES = ('docs/repeat_systems_proteostasis_plan.md','src/vhcell/systems_proteostasis.py',
         'scripts/systems_proteostasis_issue.py','tests/test_systems_proteostasis.py',
         'tests/test_systems_proteostasis_issue.py','scripts/systems_cell_issue.py',
         'scripts/systems_cell_bridge.py','src/vhcell/systems_cell.py')


def admitted(event,args):
    if event=='open' and isinstance(args[0],(bytes,str)):
        path = os.path.abspath(os.fsdecode(args[0]))
        if '/score_only/' in path or path.endswith('GSE69822_RNA-Seq_Raw_Counts.txt.gz'):
            raise PermissionError('Do not supply response measurements')


def inventory(root,pin,names):
    receipt = root/'issued.json'
    if digest(receipt)!=pin:
        raise ValueError('Unrecognized release')
    registered = json.loads(receipt.read_bytes())['files']
    files = {k:root/k for k in names}
    if not all(digest(v)==registered[k] for k,v in files.items()):
        raise ValueError('Changed input')
    return files


def inputs(cell,atlas):
    driver = inventory(cell/'issued',ISSUE,['drivers.json'])['drivers.json']
    forcing = np.asarray(json.loads(driver.read_bytes())['tight'])
    names = ['signaling','transcription','pathways','pathways_shuffle','gpr','gpr_shuffle']
    paths = inventory(atlas/'issued',ATLAS,[k+'.npz' for k in [*names,'metadata']])
    with np.load(paths['metadata.npz']) as f:
        meta = dict(f)
    layers = {k:sparse.load_npz(paths[k+'.npz']) for k in names}
    if (len(meta['genes'])!=19301 or meta['modeled'].sum()!=6486 or
            layers['signaling'].nnz!=19451 or layers['transcription'].nnz!=44764):
        raise ValueError('Unexpected signed or coding coverage')
    return forcing,meta,layers


def movement(net,pred):
    moved = {k:abs(v).max(axis=0)>.001 for k,v in pred.items() if k!='free'}
    moved['activity'][net.clamps] = False
    changes = {k:int(mask.sum()) for k,mask in moved.items()}
    supports = dict(direct=net.direct,peer=net.support>0,other=(~net.direct)&(net.support==0))
    def count(k):
        return {name:int((mask&moved[k]).sum()) for name,mask in supports.items()}
    gap = abs(pred['free']+.75*np.exp2(pred['engaged'])@net.w-1)
    return dict(changes=changes,states_moving=sum(changes.values()),rna_by_support=count('rna'),
                protein_by_support=count('protein'),free_range=[float(pred['free'].min()),float(pred['free'].max())],
                resource_discrepancy=float(gap.max()),peak={k:float(abs(v).max()) for k,v in pred.items() if k!='free'})


def assemble(meta,layers,mode):
    suffix = '_shuffle' if mode=='shuffled' else ''
    return Circuit(meta,layers['signaling'],layers['transcription'],
                   layers['pathways'+suffix][:,meta['pathway_use']],
                   layers['gpr'+suffix][:,meta['gpr_use']],mode)


def issue(cell,atlas,dest):
    code = {name:digest(REPO/name) for name in FILES}
    if code[FILES[0]]!=PLAN:
        raise ValueError('Different plan')
    forcing,meta,layers = inputs(cell,atlas)
    report = dict(code=code,atlas=ATLAS,cell=ISSUE,minutes=CLOCKS,nominee='full',modes={},files={})
    dest.mkdir()
    for name in ('full','zero','tiny','half_step',*[k for k in MODES if k not in ('full','zero')]):
        start = time.monotonic()
        mode = 'full' if name in ('tiny','half_step') else name
        net = assemble(meta,layers,mode)
        if len(net.nodes)!=6543:
            raise ValueError('Signal axis changed')
        driver = forcing.copy()
        if name=='tiny':
            driver[:,1:] *= 1e-12
        prediction = simulate(net,CLOCKS,driver,.5 if name=='half_step' else 1.)
        info = movement(net,prediction)
        if name=='full':
            baseline = prediction
            supported = int(net.direct.sum()+(net.support>0).sum())
            report['dimensions'] = dict(genes=len(net.genes),signal=len(net.nodes),clamps=4,
                signed=int(net.direct.sum()),peer=int((net.support>0).sum()),
                demand=int((net.w>0).sum()),engagement_proxies=int((meta['basal'][:,:2]>0).all(1).sum()),
                stored_states=4*len(net.genes)+2*len(net.nodes)-4,
                excluding_unresponsive_rna=2*len(net.genes)+2*supported+2*len(net.nodes)-4)
        info['difference'] = {k:float(abs(v-baseline[k]).max()) for k,v in prediction.items()}
        if name=='zero' and (max(info['peak'].values())>1e-11 or np.max(abs(prediction['free']-.25))>1e-11):
            raise ArithmeticError('Unforced equilibrium drift')
        if mode!='unlimited' and info['resource_discrepancy']>1e-11:
            raise ArithmeticError('Resource imbalance')
        if mode=='unlimited':
            info['resource_discrepancy']=None
        report['modes'][name] = info
        path = dest/(name+'.npz')
        with path.open('xb') as f:
            np.savez_compressed(f,genes=net.genes,nodes=net.nodes,minutes=CLOCKS,**prediction)
        with np.load(path) as f:
            for k,v in prediction.items():
                np.testing.assert_array_equal(f[k],v)
        report['files'][path.name] = digest(path)
        print(name,round(time.monotonic()-start,2),info['states_moving'],info['peak']['rna'],
              info['peak']['protein'],info['free_range'],flush=True)
    if any(digest(REPO/k)!=v for k,v in code.items()):
        raise ValueError('Changed program during issuance')
    with (dest/'issued.json').open('x') as out:
        json.dump(report,out,indent=2,allow_nan=False)
    print('Issued',digest(dest/'issued.json'),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('cell','atlas','dest'):
        parser.add_argument(key,type=Path)
    sys.addaudithook(admitted)
    issue(**vars(parser.parse_args()))
