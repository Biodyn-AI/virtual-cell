"""1050. Add a same-prior contest to authenticated 1022 chromosome errors."""
import csv
import gzip
import json
from pathlib import Path
import sys
import numpy as np
from scripts import early1050_issue as pulse
from scripts import systems_pause_verify as old
from vhcell.systems_field import build_field
from vhcell.systems_source_field import compare

SCORES = '110e426f24d1c54a2fd25419039fa339958d45051050e6cdb7be32a060e81b1d'
ISSUE = '7cc69652bcac67870151701b299a8d8b77a0915963060f1314cabac02d8c37f2'
SOURCE = '06ee12770a3c168457e70685240096711f59e00b826735f5766294493d5039a3'
ANCHORS = ['zero','1022.coupled']
PRIMARY = ('GSE69822_coding','GSE69822_modeled','Weizmann_coding','Weizmann_modeled')
NOMINEE = pulse.NAMES[0]


def competition(labels,permitted):
    previous,spec = build_field(labels)
    direct = [i for i,(a,b,_) in enumerate(spec) if permitted[a] and permitted[b]]
    local,design = build_field([*pulse.NAMES,*ANCHORS])
    # Each new control may mix with other controls or either anchor.
    keep = [i for i,(a,b,_) in enumerate(design) if a==b or (0<a<9 and a<b)]
    names = [local[i] for i in keep[:9]]+[local[i] for i in keep[11:]]+previous
    fresh = len(keep)-2
    assert len(set(names))==len(names) and fresh==141
    controls = np.arange(1,fresh)
    original = fresh+np.asarray(direct)
    fields = dict(unchanged=np.array([names.index('zero')]),parent=np.array([names.index('1022.coupled')]),
                  same_prior=controls,prior_direct=original,combined=np.r_[controls,original],
                  wider=np.arange(1,len(names)))
    return names,[design[i] for i in keep],fields


def reconstruct(ids,gene,time,parent,small):
    """Expand only the matching query rows, with an explicit flat-background control."""
    original = parent[time,gene]
    x = np.broadcast_to(original,(11,len(gene))).copy()
    x[8:10] = 0.
    local = np.full(parent.shape[1],-1,dtype=int)
    local[ids] = np.arange(len(ids))
    matched = local[gene]>=0
    x[:9,matched] = small[:,time[matched],local[gene[matched]]]
    return x


def measure(x,chrom,y,width,parts):
    return np.stack([np.bincount(chrom,weights=abs(w*x[a]+(1-w)*x[b]-y),minlength=width)
                     for a,b,w in parts],1)


def inputs(root):
    note = json.loads(pulse.check(root/'issued.json',ISSUE).read_bytes())
    pulse.check('results/early1050_issued.json',ISSUE)
    pulse.lock(root,'issue',SOURCE)
    assert note['parent']==pulse.PARENT and note['reference']==pulse.REFERENCE and note['models']==pulse.NAMES
    pulse.check(root/'public/direct.csv',pulse.REFERENCE)
    with np.load(pulse.check(root/'predictions.npz',note['forecast'])) as f:
        ids,pred = f['index'],f['pred']
        genes,t,_,base = pulse.background()
        np.testing.assert_array_equal(f['minutes'],t)
        np.testing.assert_array_equal(f['genes'],genes[ids])
    with np.load(pulse.check(pulse.ATLAS,pulse.CATALOG)) as f:
        meta = {k:f[k] for k in ('genes','chromosome','modeled','pathway_reachable','gpr_reachable')}
    np.testing.assert_array_equal(meta['genes'],genes)
    history = old.read(Path('results/systems_pause_scores.json.gz'),SCORES)
    assert history['issued']==pulse.PARENT and len(history['files'])==44
    return history,old.assays(history['assays']),meta,t,ids,pred,base


def validate_rows(rows,groups):
    # The historical comparator also emits each group winner as a fixed rival.
    winners = {row['winner'] for row in rows if row['comparison'] in groups}
    expected = set(pulse.NAMES[1:])|set(groups)|winners
    assert len(rows)==len(expected) and {r['comparison'] for r in rows}==expected


def panel(key,archive,observations,meta,t,ids,pred,base,ledger):
    names,parts,groups = ledger
    info,counts,previous = old.packet(pulse.BASE/'scores'/key,archive['files'][key])
    axis = key.rsplit('_',1)[1]
    roster = info['genes_by_chromosome']
    values = []
    for i,series in enumerate(info['series']):
        coverage,g,clock,c,y = old.align(meta,t,observations[series],axis,roster)
        assert coverage==archive['coverage'][series+'_'+axis]
        np.testing.assert_array_equal(np.bincount(c,minlength=len(roster)),counts[i])
        x = reconstruct(ids,g,clock,base,pred)
        table = measure(x,c,y,len(roster),parts)
        for j,k in enumerate(ANCHORS,9):
            old.near(table[:,j],previous[i,:,names.index(k)-141],tol=2.e-8)
        values.append(np.c_[table[:,:9],table[:,11:]])
    fresh = np.stack(values)
    full = np.concatenate([fresh,previous],axis=2)
    assert full.shape[-1]==len(names)
    rows = compare(full,counts,names,9,{NOMINEE:groups},16384,637)[NOMINEE]
    validate_rows(rows,groups)
    return fresh,rows


def passed(records):
    def wins(panel,keys):
        return all(panel[k]['lower_97_5']>0 and panel[k]['gain']>0 and
                   min(panel[k]['omissions'])>0 for k in keys)
    ok = all(wins(records[k],['combined']) for k in PRIMARY)
    controls = ['parent','1050.unit','1050.common','1050.shuffle','1050.curve','1050.standalone']
    return ok,ok and all(records[k][c]['lower_97_5']>0 for k in PRIMARY for c in controls)


def score(root,lock):
    pulse.lock(root,'score',lock)
    history,obs,meta,t,ids,pred,base = inputs(root)
    dest = root/'scores'
    dest.mkdir()
    records,files,rows = {},{},[]
    for j,kind in enumerate(('rna','protein')):
        labels = history['models'][kind]
        permitted = [i<87 or label.startswith(('731.','1022.')) for i,label in enumerate(labels)]
        assert sum(permitted)==109
        ledger = competition(labels,permitted)
        for key in history['files']:
            source,axis = key.rsplit('_',1)
            if axis not in ('coding','modeled') or source.endswith('protein')!=(kind=='protein'):
                continue
            fresh,report = panel(key,history,obs,meta,t,ids,pred[:,j],base[j],ledger)
            path = dest/(key+'.npy')
            with path.open('xb') as f:
                np.save(f,fresh)
            files[key] = pulse.digest(path)
            records[key] = {r['comparison']:r for r in report}
            print(key,{k:round(records[key][k]['gain_pct'],6) for k in
                       ('parent','prior_direct','same_prior','combined','wider')},flush=True)
            for row in report:
                rows.append(dict(panel=key,**{k:v for k,v in row.items() if k not in ('retained','omissions')},
                                 worst_omission=min(row['omissions'])))
    assert len(records)==22 and len(rows)==sum(map(len,records.values()))
    with (dest/'comparisons.csv').open('x',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    ok,attribution = passed(records)
    receipt = dict(study=1050,issued=ISSUE,lock=lock,previous=SCORES,panels=records,files=files,
                   table=pulse.digest(dest/'comparisons.csv'),passed=ok,attribution=attribution)
    with (dest/'summary.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(receipt,allow_nan=False).encode(),mtime=0))
    print(pulse.digest(dest/'summary.json.gz'),flush=True)


if __name__=='__main__':
    score(Path(sys.argv[1]),sys.argv[2])
