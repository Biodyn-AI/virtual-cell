"""Issue protein forecasts in isolated RNA-only processes, with no protein responses."""
from dataclasses import replace
import json
from pathlib import Path
import sys
import numpy as np
from scripts import systems_renewal_issue as parent
from scripts.systems_promoters_issue import digest, REPO, resources
from vhcell.systems_reliability import forecasts

PLAN = '2d39c7544be034c2a40100356b197693ba2880c59629fecdb0f7b2f6b39b384c'
CLOCK = '7e825413523fcf6421b79fd88fb86baf675e221bb1fb90b90c191dcddf97c515'
REFERENCE = '1988f5577574630ded40ea26101aa02bb532113af3a4f7961bee648d58872a7b'
PRIOR = {
    'Boston':('76fd52b70b5c1ab1c59baf960fe91c9abb998b7929263ca84608c47d9eb7a8b7',
              '84c5eb5ea0ec40c0473c7f73bf53ca611a3f67e45f43481a1a05a0f264c4e953'),
    'EMBL':('f4860f186d53d8f20376dd37d6086f76ce0f383b8a3eb603455c316095c1f8e2',
            'b36f8f99b5544256140258fe4420f0fde541f0107fe888fded05f3647509f636')}
RNA = {**parent.RNA,'Turku':('d47138bc6fc27cc906c900662507e04922a0e28222dc14d5f83db1365b052c6e',
                             '1540184d062513e8ea83620644507dac2fcb7f6d39d69016daf23d6cfcd7eaf6',16480)}
CODE = (*parent.CODE,'src/vhcell/systems_reliability.py','scripts/systems_reliability_issue.py',
        'tests/test_systems_reliability.py','tests/test_systems_reliability_issue.py')


def sources(root,program):
    if program not in RNA:
        raise ValueError('Unrecognized program')
    old = root/'2026-12-18-systems-renewal'
    paths = parent.paths(root,program,old,'predict')
    ref = root/'2026-12-18-systems-reference-genes'/'issued'
    paths.update(reference=ref/'reference.npz',ref_receipt=ref/'issued.json')
    if program in PRIOR:
        prior = old/'predict'/program
        paths.update(prior=prior/'protein.npz',prior_receipt=prior/'issued.json')
    else:
        paths.pop('first')
        paths.pop('estimates')
        inputs = root/'2026-12-18-systems-turku'/'inputs'
        paths.update(rna=inputs/'Turku.npz',design=inputs/'Turku.json')
        for layer in parent.LAYERS:
            paths[layer] = paths['atlas/issued/metadata.npz'].with_name(layer+'.npz')
    return paths


def references(f,genes):
    if (not np.array_equal(f['genes'],genes) or list(f['names'])!=['gene','transcript','conserved','all']
        or f['flags'].shape!=(len(genes),4) or f['flags'].dtype!=bool
        or not np.array_equal(f['flags'][:,-1],f['flags'][:,:3].all(1))):
        raise ValueError('Reference axes or membership')
    return f['flags']


def estimates(f,genes,valid,n):
    if (not np.array_equal(f['genes'],genes) or not np.array_equal(f['minutes'],[1440])
            or not np.array_equal(f['valid'],valid) or len(set(f['names']))!=n):
        raise ValueError('Incorrect prior program')
    bank = dict(zip(f['names'],f['predictions'],strict=True))
    np.testing.assert_array_equal(parent.packet(bank,valid),f['predictions'])
    return bank


def cached(program,paths,genes,valid,inputs,code):
    data = {}
    for key,pin,tag,file in zip(('first','prior_receipt'),PRIOR[program],('infer','predict'),
                             ('estimates','prior'),strict=True):
        doc = parent.authenticate(paths[key],pin)
        if (doc['stage']!=tag or doc['program']!=program or doc['plan']!=parent.PLAN
                or doc['files']['protein.npz']!=inputs[file]
                or any(doc['inputs'][k]!=inputs[k] for k in doc['inputs'].keys()&inputs.keys())
                or any(code[k]!=v for k,v in doc['code'].items())):
            raise ValueError('Changed 655 inputs')
        with np.load(paths[file]) as f:
            data[tag] = estimates(f,genes,valid,110 if tag=='infer' else 171)
            if tag=='infer':
                inferred = dict(zip(f['inferred_names'],f['inferred'],strict=True))
    for key,v in data['infer'].items():
        np.testing.assert_array_equal(v,data['predict'][key])
    return inferred,data['predict']


def issue(root,dest,program):
    paths = sources(root,program)
    out = dest/'predict'/program
    sys.addaudithook(parent.protected(paths,out))
    if digest(REPO/'docs/repeat_systems_reliability_plan.md')!=PLAN:
        raise ValueError('Changed protocol')
    resources()
    code = {s:digest(REPO/s) for s in CODE}
    inputs = {k:digest(path) for k,path in paths.items()}
    for key in paths.keys()&parent.rates.INPUTS.keys():
        if inputs[key]!=parent.rates.INPUTS[key]:
            raise ValueError('Altered static inputs')
    doc = parent.authenticate(paths['design'],RNA[program][0])
    if doc['files']!={program+'.npz':RNA[program][1]} or inputs['rna']!=RNA[program][1]:
        raise ValueError('Unexpected receiving RNA')
    atlas = parent.authenticate(paths['atlas/issued/issued.json'],parent.ATLAS)
    for k,pin,key in [('ref_receipt',REFERENCE,'reference'),
                      ('stability_receipt',parent.STABILITY,'stability'),
                      ('protein-clocks_receipt',CLOCK,'protein-clocks')]:
        note = parent.authenticate(paths[k],pin)
        if note['files'][paths[key].name]!=inputs[key]:
            raise ValueError('Altered priors')
    with np.load(paths['atlas/issued/metadata.npz']) as meta:
        genes,chrom = meta['genes'],meta['chromosome']
        with np.load(paths['rna']) as source,np.load(paths['reference']) as f:
            rna = parent.read_rna(source,genes)
            flags = references(f,genes)
        valid = np.isfinite(rna)
        if valid.sum()!=RNA[program][2]:
            raise ValueError('Incorrect RNA membership')
        c,masks,q,mass,copies = parent.rates.biology(paths,genes)
        masks['finite_rna'] = valid
        graph = parent.rates.partners(genes,valid,json.loads(paths['complexes.json'].read_bytes()))
        with np.load(paths['protein-clocks']) as f,np.load(paths['stability']) as a:
            for src,key in ((a,'rna'),(f,'protein')):
                np.testing.assert_array_equal(src['genes'],genes)
                np.testing.assert_array_equal(src['native_min'],meta[key+'_half_min'])
            protein = parent.clock(f['native_min'],f['protein_half_min'],1440.)
            shuffled = parent.clock(f['native_min'],f['protein_shuffle_min'],1440.)
            extended = parent.clock(a['native_min'],a['rna_half_min'],240.)
        if program in PRIOR:
            inferred,prior = cached(program,paths,genes,valid,inputs,code)
        else:
            field,extra,_ = parent.prepare(paths,atlas,chrom,rna,c,masks,q,mass,copies,graph,meta)
            inferred = dict(zip(extra['inferred_names'],extra['inferred'],strict=True))
            combined = replace(c,rna=extended,protein=protein)
            bank = parent.renew_bank(rna,inferred,combined,c,q,graph,mass,512)
            check = parent.candidate(inferred['posterior'],valid,combined,q,graph,1024)
            np.testing.assert_allclose(bank['renewal'],check,rtol=0.,atol=.001)
            for k in bank.keys()&field.keys():
                np.testing.assert_array_equal(bank[k],field[k])
            prior = {**bank,**field}
    print('Frozen prior bank',program,len(prior),flush=True)
    bank,info,post = forecasts(rna,inferred['shared'],inferred['posterior'],copies>0,chrom,flags,
                              c,protein,shuffled,q,graph,wait=resources)
    if len(prior)!=171 or prior.keys()&bank.keys():
        raise ValueError('Incorrect prior size or reused name')
    bank.update(prior)
    values = parent.packet(bank,valid)
    if (any(digest(paths[k])!=v for k,v in inputs.items())
            or any(digest(REPO/k)!=v for k,v in code.items())):
        raise ValueError('Source changed during simulation')
    out.mkdir(parents=True)
    with (out/'protein.npz').open('xb') as f:
        np.savez_compressed(f,genes=genes,minutes=[1440],valid=valid,names=list(bank),
                            predictions=values,posterior_mean=post['mean'],posterior_variance=post['variance'])
    record = dict(study=668,plan=PLAN,program=program,stage='predict',nominee='reliability',
                  inputs=inputs,code=code,info=info,methods=list(bank),valid=int(valid.sum()),
                  files={'protein.npz':digest(out/'protein.npz')})
    with (out/'issued.json').open('x') as outdoc:
        print(json.dumps(record,indent=2,allow_nan=False),file=outdoc)
    print(program,len(bank),info,flush=True)
    print(digest(out/'issued.json'))


if __name__=='__main__':
    issue(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
