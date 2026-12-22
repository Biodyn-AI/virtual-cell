"""Study 718. Complementary Weizmann RNA measurements on the 693 maps."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np


SOURCE = 'de918ebd2e62e1aa988898e3495b2366139786e5679efd9ba731bb78cccec17e'
STRICT = '0585108ad562e9bf152de48c354465c629ebb777f6480e5fbb6f686698ce2846'
PLAN = '44f515264d3a0adabf674ca48eb6f9efc6e4128879ccf49b46b47152f47563d6'
WIDE_PLAN = 'd36ec3c180cfa302282b4b2ae4abf799f1be8f57938c858fc33b354938b42efc'
CODE = ('scripts/systems_harvests.py','tests/test_systems_harvests.py')
META = ('genes','chromosome','minutes','samples','channels')
PROBES = ('gene_index','channel','fraction','intensity')
ALL = (0,1,2)


def normal_pressure():
    if sys.platform=='darwin':
        while subprocess.check_output(['sysctl','-n','kern.memorystatus_vm_pressure_level']).strip()!=b'1':
            time.sleep(8)


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def verified(path,pin):
    if digest(path)!=pin:
        raise ValueError(f'Unexpected file {path.name}')
    return path


def strict_rows(packet,ids):
    """Join only accepted strict probe IDs to their original linear signals."""
    pid = packet['pid']
    if (ids.ndim!=1 or not len(ids) or (np.diff(ids)<=0).any() or
            pid.ndim!=1 or len(np.unique(pid))!=len(pid)):
        raise ValueError('Nonunique or unordered probe IDs')
    order = np.argsort(pid)
    rows = np.searchsorted(pid[order],ids)
    if (rows>=len(order)).any() or not np.array_equal(pid[order[rows]],ids):
        raise ValueError('Missing strict probe')
    pick = order[rows]
    if not (packet['present'][pick]&packet['accepted'][pick]).all():
        raise ValueError('Rejected strict probe')
    return {k:packet[k][pick] for k in PROBES}


def wide_rows(packet):
    x = packet['intensity']
    present = np.isfinite(x).all(axis=(1,2))
    good = present & (x>8).all(axis=(1,2))
    if (not np.isnan(x[~present]).all() or not np.array_equal(packet['present'],present)
            or not np.array_equal(packet['accepted'],good)):
        raise ValueError('Unexpected wide coverage')
    return strict_rows(packet,np.sort(packet['pid'][good]))


def summary(x,columns):
    """x has shape [genes, fixed probe count, clock, harvest]."""
    # Select before any arithmetic, including construction of the control.
    y = x[...,columns]
    mean = y.mean(axis=-1)
    reference = mean[:,:,:1]
    differences = np.log2(mean/reference)
    curve = np.median(differences,axis=1)
    out = dict(log2fc=curve,mad=np.median(np.abs(differences-curve[:,None]),axis=1),
               baseline=np.median(np.log2(reference[:,:,0]),axis=1))
    m = len(columns)
    if m>1:
        # Resample the numerator and denominator separately. No paired cultures.
        leave = np.stack([np.delete(y,j,axis=-1).mean(axis=-1) for j in range(m)],axis=-1)
        exposed = np.median(np.log2(leave/reference[...,None]),axis=1)
        controls = np.median(np.log2(mean[...,None]/leave[:,:,:1,:]),axis=1)
        var = (m-1)*(exposed.var(axis=-1)+controls.var(axis=-1))
        var[:,0] = 0.
        out['variance'] = var
    return out


def aggregate(rows,n,verify=False):
    """Batch genes with equal probe count and bound temporary memory by probe count."""
    gene,channel,fraction,signal = (rows[k] for k in PROBES)
    if (signal.shape!=(len(gene),7,3) or gene.shape!=channel.shape or gene.shape!=fraction.shape
            or not np.isfinite(signal).all() or (signal<=8).any() or not np.isin(channel,(0,1)).all()
            or not ((fraction>=0)&(fraction<=1)).all() or not ((gene>=0)&(gene<n)).all()):
        raise ValueError('Invalid retained probe set')
    counts = np.zeros((4,n),np.int32)
    output = dict(retained=counts)
    for prefix in ('','pair_','single_'):
        shape = (3,4,n) if prefix else (4,n)
        output[prefix+'baseline'] = np.full(shape,np.nan)
        for key in ('log2fc','mad','variance'):
            if prefix!='single_' or key!='variance':
                output[prefix+key] = np.full((*shape,7),np.nan)
    intron = channel==1
    checks = 0
    for ch,keep in enumerate((~intron,intron,intron&(fraction<.5),intron&(fraction>=.5))):
        counts[ch] = np.bincount(gene[keep],minlength=n)
        order = np.flatnonzero(keep)
        order = order[np.argsort(gene[order],kind='stable')]
        starts = np.cumsum(counts[ch])-counts[ch]
        valid = counts[ch]>=4 if ch<2 else (counts[ch]>=2)&(counts[1]>=4)
        for width in np.unique(counts[ch,valid]):
            grouped = np.flatnonzero(valid&(counts[ch]==width))
            stride = max(1,6000//int(width))
            for i in range(0,len(grouped),stride):
                if verify and len(grouped)>100:
                    normal_pressure()
                ids = grouped[i:i+stride]
                x = signal[order[starts[ids,None]+np.arange(width)]]
                for key,value in summary(x,ALL).items():
                    output[key][ch,ids] = value
                for f in ALL:
                    other = tuple(k for k in ALL if k!=f)
                    pair = summary(x,other)
                    if verify:
                        # Keep 693 eligibility fixed and perturb every held column, including zero.
                        changed = x.copy()
                        changed[...,f] = 2.*x[...,f]+np.arange(1.,8.)
                        trial = summary(changed,other)
                        if any(v.tobytes()!=trial[k].tobytes() for k,v in pair.items()):
                            raise ArithmeticError('Held column changed complementary inputs')
                        checks += len(ids)
                    for prefix,block in [('single_',summary(x,(f,))),('pair_',pair)]:
                        for key,value in block.items():
                            output[prefix+key][f,ch,ids] = value
    return output,checks


def agreement(fields,archive):
    if not np.array_equal(fields['retained'],archive['retained']):
        raise ValueError('Coverage differs from the original probe map')
    errors = {}
    for key in ('log2fc','mad','variance'):
        x,y = fields[key],archive[key]
        if (x.shape!=y.shape or np.isinf(y).any() or np.isinf(x).any()
                or not np.array_equal(np.isnan(x),np.isnan(y))):
            raise ValueError('Changed measurement support')
        gap = float(np.nanmax(abs(x-y)))
        if not gap<=1.e-11:
            raise ValueError('Unexpected three-harvest discrepancy')
        errors[key] = gap
    return errors


def issue(folder,mode):
    if mode not in ('strict','wide'):
        raise ValueError('Specify strict or wide')
    strict = mode=='strict'
    plan = PLAN if strict else WIDE_PLAN
    verified(folder/'plan.md',plan)
    repo = Path(__file__).resolve().parents[1]
    code = {k:digest(repo/k) for k in CODE}
    original = folder.parent/'2026-12-18-systems-nascent'/'issued'
    review = folder.parent/'2026-12-18-systems-nascent-review'
    source = json.loads(verified(original/'issued.json',SOURCE).read_bytes())
    ref = json.loads(verified(review/'strict.json',STRICT).read_bytes()) if strict else source
    if ref['study']!=693 or (strict and ref['source']!=SOURCE):
        raise ValueError('Incorrect mapping version')
    path = review/'strict.npz' if strict else original/'nascent.npz'
    raw = original/'probes.npz'
    normal_pressure()
    with np.load(verified(path,ref['files'][path.name])) as archive:
        fields = {k:archive[k] for k in META}
        np.testing.assert_equal(fields['minutes'],[0,20,40,60,120,240,480])
        np.testing.assert_equal(fields['channels'],['exon','intron','proximal','distal'])
        np.testing.assert_equal(fields['samples'],np.array([f'GSM{i}' for i in range(601318,601339)]).reshape(7,3))
        if fields['genes'].shape!=fields['chromosome'].shape or len(set(fields['genes']))!=19301:
            raise ValueError('Wrong coding roster')
        with np.load(verified(raw,source['files'][raw.name])) as probes:
            rows = strict_rows(probes,archive['pid']) if strict else wide_rows(probes)
        normal_pressure()
        measured,checks = aggregate(rows,len(fields['genes']),verify=True)
        gaps = agreement(measured,archive)
    valid = np.isfinite(measured['baseline'])
    coverage = dict(genes=valid.sum(1).tolist(),retained=measured['retained'].sum(1).tolist(),
                    paired=int((valid[0]&valid[1]).sum()),positional=int(valid.all(0).sum()))
    if checks!=3*valid.sum() or any(ref['coverage'][k]!=v for k,v in coverage.items()):
        raise ValueError('Unexpected coverage or missing checks')
    fields.update(measured)
    normal_pressure()
    output = folder/'issued'
    output.mkdir()
    target = output/'harvests.npz'
    with target.open('xb') as f:
        np.savez_compressed(f,**fields)
    with np.load(target) as packet:
        if set(packet.files)!=set(fields):
            raise ValueError('Unexpected exported fields')
        for k,v in fields.items():
            np.testing.assert_array_equal(packet[k],v)
    if code!={k:digest(repo/k) for k in CODE}:
        raise ValueError('Code changed during issue')
    report = dict(study=718 if strict else '718b',plan=plan,source=SOURCE,strict=STRICT if strict else None,
                  code=code,files={target.name:digest(target)},coverage=coverage,
                  verification=dict(triplet_errors=gaps,unchanged_pairs=checks))
    receipt = output/'issued.json'
    receipt.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(mode,coverage,report['verification'],digest(receipt),flush=True)


if __name__=='__main__':
    issue(Path(sys.argv[1]).resolve(),sys.argv[2])
