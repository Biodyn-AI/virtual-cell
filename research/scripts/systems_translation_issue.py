"""Issue conditional RNA-to-protein changes without accessing receiving protein values."""
import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path
import platform

import numpy as np
import scipy

from vhcell.systems_regulation import load_evidence
from vhcell.systems_translation import Clocks, adaptive, alternatives


ROOT = Path(__file__).resolve().parents[1]
PLAN = 'docs/systems_translation_plan.md'
CHASE = 'results/human_mature_rna_chase_fit.json.gz'
CODE = ('src/vhcell/systems_translation.py','scripts/systems_translation_issue.py',
        'tests/test_systems_translation.py','tests/test_systems_translation_issue.py')
PINS = {
    'cell/issued/issued.json':'ad6cf3144c75ec3ae899c102ecf7654a318fcce2c24c7b737813756d1366bdd3',
    'cell/issued/kinetics.csv':'0629f917f0218f5d69baaf0a6bcfee2db50498ae99d846bac8710dd380cf6447',
    'adaptation/issued/full.npz':'14d3b1de6988674c50b50a115f9e8c544689d52fca97fbe9be391ea93b07d4f2',
    'feedback/issued/full.npz':'f8dbf5011d1ac5cde046546ea2a517e5303eebc457fd206e4c253210999a7283',
    'protein-reference/design.json':'4f2ae2beb9fc477b7ecaf1ebdf558474e797e3c25b458894e5639d5a223d6159',
    'late-reference/design.json':'f66f7cc9191fc9232e354301435a85984bd5688969d668eba2c0217280895f7d',
    'late-reference/score_only/GSE282654.npz':'fbb269a6907641cfc4f18d7d5cda9c0466c66ae1450a43beca033c63ebb71735',
}


def digest(path):
    with path.open('rb') as f:
        return file_digest(f,'sha256').hexdigest()


def authenticate(paths, pins):
    for name,pin in pins.items():
        if digest(paths[name]) != pin:
            raise ValueError(f'Checksum failed for {name}')


def aligned(target, names, vector, fallback):
    if (len(set(target))!=len(target) or len(set(names))!=len(names)
            or np.shape(vector)!=(len(names),)):
        raise ValueError('Nonunique symbols or misaligned values')
    values = dict(zip(names,vector,strict=True))
    return np.array([values.get(g,fallback) for g in target],float)


def align_response(target, design, packet):
    values = packet['log2fc']
    if (design['minutes']!=[1440] or not np.array_equal(packet['minutes'],[1440])
            or not np.array_equal(packet['genes'],design['genes'])
            or values.shape!=(len(design['genes']),1) or np.any(np.isinf(values))
            or ('valid' in packet and not np.array_equal(packet['valid'],np.isfinite(values)))):
        raise ValueError('Incorrect RNA assay identity, clock or coverage')
    return aligned(target,design['genes'],values[:,0],np.nan)


def align_direct(target, packet, original):
    times, values = packet['minutes'],packet['protein']
    if (not np.array_equal(packet['genes'],original) or len(set(times))!=len(times)
            or 1440 not in times or values.shape!=(len(times),len(original)) or not np.isfinite(values).all()):
        raise ValueError('Malformed direct model prediction')
    return aligned(target,original,values[list(times).index(1440)],0.)


def clock_table(evidence, genes, original):
    if len(set(genes))!=len(genes) or not set(genes)<=evidence.catalog.keys():
        raise ValueError('Require unique approved symbols')

    def numeric(mapping, fallback):
        return np.array([mapping.get(g,fallback) for g in genes],float)

    def present(mapping):
        return np.array([g in mapping for g in genes],bool)

    clocks = Clocks(np.minimum(120.,2 + numeric(evidence.spans,16000)/2000),
                    numeric(evidence.rna_minutes,240.),numeric(evidence.protein_minutes,1440.),
                    numeric(evidence.demand,0.))
    masks = dict(modeled=present(set(original)), span_known=present(evidence.spans),
                 rna_measured=present(evidence.rna_minutes), protein_measured=present(evidence.protein_minutes),
                 demand=clocks.demand>0)
    return clocks,masks


def validate_prior(evidence, rows):
    genes = [r['gene'] for r in rows]
    clocks,masks = clock_table(evidence,genes,genes)
    fields = dict(delay_min=clocks.delay,rna_half_min=clocks.rna,protein_half_min=clocks.protein,
                  mass_fraction=clocks.demand/clocks.demand.sum())
    for name,expected in fields.items():
        if not np.array_equal(expected,[float(r[name]) for r in rows]):
            raise ValueError(f'Inconsistent historical {name}')
    for name in ('span_known','rna_measured','protein_measured'):
        if any(str(v)!=r[name] for v,r in zip(masks[name],rows)):
            raise ValueError(f'Inconsistent historical {name} assignment')
    return genes


def issue(analyses, output):
    # The only protein assay path is the roster. All quantitative protein inputs are earlier simulations or priors.
    def path(name):
        return analyses/('2026-12-18-systems-'+name)

    inputs = dict(PINS)
    files = {key:path(key) for key in inputs}
    authenticate(files,inputs)
    prior = json.loads(files['cell/issued/issued.json'].read_bytes())
    inputs.update({'cell/sources/'+k:v for k,v in prior['sources'].items()})
    files = {key:path(key) for key in inputs}
    code = {PLAN:'edf1112f7ddd76bab88324433f0f8f954e2a423edf3193692193197d0f7e717a',
            CHASE:prior['native'][Path(CHASE).name],
            'src/vhcell/systems_regulation.py':prior['code']['src/vhcell/systems_regulation.py'],
            **{name:digest(ROOT/name) for name in CODE}}
    paths = {name:ROOT/name for name in code}
    authenticate(paths,code)
    authenticate(files,inputs)
    evidence = load_evidence(path('cell/sources'),ROOT/CHASE)
    with files['cell/issued/kinetics.csv'].open() as f:
        original = validate_prior(evidence,list(csv.DictReader(f)))
    if len(original)!=6486 or original!=sorted({g for _,g in evidence.transcription}):
        raise ValueError('Unexpected original network roster')
    design = json.loads(files['protein-reference/design.json'].read_bytes())
    genes = design['genes']
    if (set(design)!={'genes','minutes'} or design['minutes']!=[60,1440]
            or len(genes)!=7245 or genes!=sorted(set(genes))):
        raise ValueError('Incorrect protein design')
    clocks,masks = clock_table(evidence,genes,original)
    rna_design = json.loads(files['late-reference/design.json'].read_bytes())['GSE282654']
    with np.load(files['late-reference/score_only/GSE282654.npz']) as f:
        rna = align_response(genes,rna_design,f)
    masks['finite_rna'] = np.isfinite(rna)
    masks['matched'] = masks['modeled'] & masks['finite_rna']
    if int(masks['matched'].sum())!=2760:
        raise ValueError('Unexpected matched design count')
    coverage = {label:{key:int((mask&members).sum()) for key,mask in masks.items()} for label,members in
                [('design',np.ones(len(genes),bool)), ('matched',masks['matched']),
                 ('outside',~masks['modeled'] & masks['finite_rna'])]}
    print('Coverage',coverage,flush=True)
    values = {}
    for model,folder in [('601.full','adaptation'),('603.full','feedback')]:
        with np.load(files[folder+'/issued/full.npz']) as f:
            values[model] = align_direct(genes,f,original)
    issued = alternatives(rna,clocks,masks)
    finer = alternatives(rna,clocks,masks,256)
    if list(issued)!=list(finer):
        raise ArithmeticError('Different controls on the finer grid')
    gaps = {key:float(np.max(abs(value-finer[key]))) for key,value in issued.items()}
    oracle = adaptive(np.where(masks['finite_rna'],rna,0.),clocks)
    gaps['adaptive'] = float(np.max(abs(issued['translation']-np.where(masks['finite_rna'],oracle,0.))))
    if not np.isfinite(list(gaps.values())).all() or max(gaps.values())>1e-7:
        raise ArithmeticError(f'Integral failed {gaps}')
    print('Maximum quadrature difference',max(gaps.values()),'adaptive',gaps['adaptive'],flush=True)
    values.update(issued)
    predictions = np.stack(list(values.values()))[:,:,None]
    if (predictions.shape!=(53,7245,1) or not np.isfinite(predictions).all()
            or np.any(values['zero']) or list(values)[-1]!='translation'
            or np.any(predictions[2:,~masks['finite_rna']])):
        raise ArithmeticError('Unusable forecast bank')
    if not np.array_equal(values['rna_1000'],np.nan_to_num(rna)):
        raise ArithmeticError('RNA control mismatch')
    authenticate(files,inputs)
    authenticate(paths,code)
    output.mkdir(exist_ok=False)
    packet = dict(genes=np.asarray(genes),minutes=np.array([1440]),names=np.asarray(list(values)),
                  predictions=predictions,**masks)
    filename = output/'protein.npz'
    with filename.open('xb') as f:
        np.savez_compressed(f,**packet)
    with np.load(filename) as saved:
        if set(saved.files)!=set(packet) or any(not np.array_equal(saved[k],v) for k,v in packet.items()):
            raise IOError('Saved prediction mismatch')
    receipt = dict(study=614,nominee='translation',conditional_rna='GSE282654',minutes=[1440],
                   methods=list(values),files={filename.name:digest(filename)},coverage=coverage,
                   code=code,inputs=inputs,quadrature_gaps=gaps,original_clocks_verified=len(original),
                   python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__)
    with (output/'issued.json').open('x') as f:
        json.dump(receipt,f,indent=2,allow_nan=False)
    print('Predictions',receipt['files'][filename.name])
    print('Issued',digest(output/'issued.json'))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('analyses',type=Path)
    parser.add_argument('output',type=Path)
    issue(**vars(parser.parse_args()))
