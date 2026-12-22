"""Separate RNA-only preparation and protein prediction for study 655. One process per program."""
from dataclasses import replace
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy import sparse

from scripts import systems_protein_rates_issue as rates
from scripts.systems_promoters_issue import ATLAS, STABILITY, REPO, digest, resources
from vhcell.systems_renewal import infer, candidate, renew_bank
from vhcell.systems_translation import alternatives

PLAN = 'ba36dd974c6071048ea8ee2f19ea0e69067bc46bdbfe69d4d0fe5b807d723797'
STUDY = '96c3caf903e1b143965fa2896dd22c2168c9410be963636f35d1993f2b01d0be'
RNA = {
    'Boston':('4618e92a45f7c835eb326e4642b4aa0040b1cff06923b9d20984586c645223c2',
              'f482ff0711f0836bd472a54dc084350e093d951c617dc382322671851620e4e1',18205),
    'EMBL':('eddc7023896a88a91c2e5a80e233b776de350278abc753ff13bdec57c555b676',
            '3478118527bfda6d6ae20e599914bda9ed16cf2a4fe0fa696325c931f790dc96',13269)}
LAYERS = ('transcription','pathways','gpr')
CODE = ('scripts/systems_renewal_issue.py','src/vhcell/systems_renewal.py',
        'tests/test_systems_renewal.py','tests/test_systems_renewal_issue.py',
        'scripts/systems_protein_rates_issue.py','scripts/systems_promoters_issue.py',
        'src/vhcell/systems_translation.py','src/vhcell/systems_proteostasis.py',
        'src/vhcell/systems_protein_rates.py','scripts/systems_translation_issue.py')


def protected(paths,dest):
    guard = rates.guard(paths,dest)
    def audit(event,args):
        guard(event,args)
        if event=='open' and isinstance(args[0],(bytes,str)):
            name = os.path.realpath(os.fsdecode(args[0]))
            if name.endswith(('.xls','.xlsx','.txt','.tar','.bz2','.h5ad')) or '/results/' in name:
                raise PermissionError(name)
    return audit


def read_rna(f,genes):
    z = f['log2fc']
    if (set(f.keys())!={'genes','minutes','log2fc','valid'}
            or not np.array_equal(f['genes'],genes) or not np.array_equal(f['minutes'],[1440])
            or z.shape!=(len(genes),1) or np.isinf(z).any()
            or not np.array_equal(np.isfinite(z),f['valid'])):
        raise ValueError('Incorrect RNA order, mask or clock')
    return z[:,0]


def clock(native,extended,default):
    valid = np.isfinite(native)
    if (native.shape!=extended.shape or np.isinf(extended).any()
            or not np.array_equal(extended[valid],native[valid]) or (extended<=0).any()):
        raise ValueError('Native rate replaced or invalid')
    return np.where(np.isnan(extended),default,extended)


def packet(bank,valid):
    matrix = np.stack(list(bank.values()))
    if (matrix.shape!=(len(bank),len(valid)) or not np.isfinite(matrix).all()
            or matrix[:,~valid].any()):
        raise ValueError('Invalid forecast')
    return matrix


def authenticate(path,pin):
    if digest(path)!=pin:
        raise ValueError('Wrong source '+str(path))
    return json.loads(path.read_bytes())


def paths(analyses,program,dest,stage):
    old = rates.sources(analyses)
    files = {k:old[k] for k in ('atlas/issued/issued.json','atlas/issued/metadata.npz',
                                rates.RULER,'complexes.json')}
    base = analyses/'2026-12-18-systems-tgfb-reference/inputs'
    files.update(rna=base/(program+'.npz'),design=base/(program+'.json'))
    if stage=='infer':
        for name in LAYERS:
            files[name] = files['atlas/issued/metadata.npz'].with_name(name+'.npz')
    elif stage=='predict':
        for key in ('stability','protein-clocks'):
            root = analyses/('2026-12-18-systems-'+key)/'issued'
            files[key] = root/('stability.npz' if key=='stability' else 'priors.npz')
            files[key+'_receipt'] = root/'issued.json'
        files['first'] = dest/'infer'/program/'issued.json'
        files['estimates'] = dest/'infer'/program/'protein.npz'
    else:
        raise ValueError('Unrecognized stage')
    return files


def prepare(files,atlas,chrom,rna,c,masks,q,mass,copies,graph,meta):
    layers = []
    for key in LAYERS:
        if digest(files[key])!=atlas['files'][key+'.npz']:
            raise ValueError('Changed annotation graph')
        matrix = sparse.load_npz(files[key]).tocsr()
        select = {'pathways':meta['pathway_use'],'gpr':meta['gpr_use'],
                  'transcription':matrix.getnnz(0)>0}[key]
        layers.append(matrix[:,select].tocsr())
    print('Inferring RNA',flush=True)
    inferred = infer(rna,chrom,(*layers,graph),copies>0)
    resources()
    print('614 controls',flush=True)
    field = alternatives(rna,c,masks)
    resources()
    print('639 controls',flush=True)
    old = rates.alternatives(rna,c,masks,q,mass,copies,graph)
    if len(old)!=59 or set(field)&set(old):
        raise ValueError('Control label mismatch')
    return {**field,**old},dict(inferred_names=np.array(list(inferred)),
                                 inferred=packet(inferred,np.isfinite(rna))),{}


def forecast(files,program,pins,rna,c,q,mass,graph,genes,meta,code):
    first = authenticate(files['first'],pins[0])
    if (first['program']!=program or first['stage']!='infer' or first['code']!=code
            or first['plan']!=PLAN or first['files']['protein.npz']!=digest(files['estimates'])):
        raise ValueError('Prior stage mismatch')
    with np.load(files['estimates']) as f:
        np.testing.assert_array_equal(f['genes'],genes)
        np.testing.assert_array_equal(f['valid'],np.isfinite(rna))
        inferred = dict(zip(f['inferred_names'],f['inferred'],strict=True))
        controls = dict(zip(f['names'],f['predictions'],strict=True))
    for k in first['inputs'].keys()&files.keys():
        if first['inputs'][k]!=digest(files[k]):
            raise ValueError('Changed source '+k)
    updated = {}
    for key,pin,tag,default in [('stability',STABILITY,'rna',240.),
                                ('protein-clocks',pins[1],'protein',1440.)]:
        ref = authenticate(files[key+'_receipt'],pin)
        name = files[key].name
        if ref['files'][name]!=digest(files[key]):
            raise ValueError('Changed rate panel')
        column = tag+'_half_min'
        with np.load(files[key]) as f:
            np.testing.assert_array_equal(genes,f['genes'])
            np.testing.assert_array_equal(meta[column],f['native_min'])
            updated[tag] = clock(f['native_min'],f[column],default)
    combined = replace(c,**updated)
    valid = np.isfinite(rna)
    bank = renew_bank(rna,inferred,combined,c,q,graph,mass,512)
    resources()
    check = candidate(inferred['posterior'],valid,combined,q,graph,1024)
    gap = abs(bank['renewal']-check).max()
    if not np.isfinite(gap):
        raise ArithmeticError('Nonfinite precision check')
    for key in controls.keys()&bank.keys():
        np.testing.assert_array_equal(controls[key],bank[key])
    return {**bank,**controls},{},dict(numerical_error=float(gap),antecedents=pins)


def issue(analyses,dest,program,stage,*pins):
    if program not in RNA or (len(pins),stage) not in ((0,'infer'),(2,'predict')):
        raise ValueError('Unknown program or missing input pins')
    files = paths(analyses,program,dest,stage)
    target = dest/stage/program
    if target.exists():
        raise FileExistsError(target)
    sys.addaudithook(protected(files,target))
    if (digest(REPO/'docs/repeat_systems_renewal_plan.md')!=PLAN
            or digest(REPO/'docs/systems_tgfb_reference_plan.md')!=STUDY):
        raise ValueError('Protocol mismatch')
    code = {k:digest(REPO/k) for k in CODE}
    resources()
    inputs = {k:digest(p) for k,p in files.items()}
    for key in files.keys()&rates.INPUTS.keys():
        if inputs[key]!=rates.INPUTS[key]:
            raise ValueError('Static reference mismatch')
    atlas = authenticate(files['atlas/issued/issued.json'],ATLAS)
    spec = authenticate(files['design'],RNA[program][0])
    if spec['files']!={program+'.npz':RNA[program][1]} or inputs['rna']!=RNA[program][1]:
        raise ValueError('Wrong receiving RNA')
    with np.load(files['atlas/issued/metadata.npz']) as meta, np.load(files['rna']) as source:
        genes = meta['genes']
        rna = read_rna(source,genes)
        valid = np.isfinite(rna)
        if valid.sum()!=RNA[program][2]:
            raise ValueError('RNA support changed')
        c,masks,q,mass,copies = rates.biology(files,genes)
        masks['finite_rna'] = valid
        graph = rates.partners(genes,valid,json.loads(files['complexes.json'].read_bytes()))
        if stage=='infer':
            bank,additional,check = prepare(files,atlas,meta['chromosome'],rna,c,masks,q,mass,copies,graph,meta)
        else:
            bank,additional,check = forecast(files,program,pins,rna,c,q,mass,graph,genes,meta,code)
    values = packet(bank,valid)
    if any(digest(files[k])!=v for k,v in inputs.items()) or any(digest(REPO/k)!=v for k,v in code.items()):
        raise ValueError('Source changed during inference')
    target.mkdir(parents=True)
    with (target/'protein.npz').open('xb') as f:
        np.savez_compressed(f,genes=genes,minutes=np.array([1440]),valid=valid,names=list(bank),
                            predictions=values,**additional)
    record = dict(plan=PLAN,program=program,stage=stage,code=code,inputs=inputs,
                  methods=list(bank),valid=int(valid.sum()),links=int(graph.nnz),
                  files={'protein.npz':digest(target/'protein.npz')},**check)
    with (target/'issued.json').open('x') as out:
        print(json.dumps(record,indent=2,allow_nan=False),file=out)
    print(program,len(bank),check,flush=True)
    print(digest(target/'issued.json'))


if __name__=='__main__':
    issue(Path(sys.argv[1]),Path(sys.argv[2]),*sys.argv[3:])
