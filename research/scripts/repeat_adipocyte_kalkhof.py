"""Issue the baseline-to-day-10 protein forecast using early Kalkhof RNA only."""
import argparse
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
import warnings

import numpy as np
from repeat_adipocyte_rna_protein import COUPLINGS,estimators,locus,munich,source_data
from repeat_turnover_external_data import digest
from repeat_turnover_fibroblast134 import protect


def kinetic_response(changes,rate,coupling):
    protein=np.ones(len(changes))
    for exposure,days in zip(changes.T,(2.,6.)):
        retention=np.exp(-rate*days)
        protein=retention*protein+(1-retention)*np.exp2(coupling*exposure)
    return np.log2(protein)


def recipient_adjusted(protein,historical,receiving,rate,coupling):
    return protein+kinetic_response(receiving,rate,coupling)-kinetic_response(historical,rate,coupling)


def read_receiving_array(root,aliases):
    forward={}
    with gzip.open(root/'source/kalkhof_gpl.gz','rt') as file:
        for record in csv.reader(file,delimiter='\t'):
            if len(record)>3 and record[0].endswith('_at'):
                mapped=locus(record[2],aliases)
                if mapped:forward[record[0]]=mapped
    samples=('GSM3502458','GSM3502459','GSM3502462','GSM3502464')
    collected=defaultdict(list);probes=defaultdict(list)
    with gzip.open(root/'source/array_matrix.gz','rt') as file:
        indices=None
        for row in csv.reader(file,delimiter='\t'):
            if row and row[0]=='ID_REF':
                indices=[row.index(s) for s in samples]
            elif indices and row[0] in forward:
                gene=forward[row[0]];probes[gene].append(row[0])
                v=np.array([float(row[i]) for i in indices]);v[~(v>0)]=np.nan
                collected[gene].append(np.log2(v))
    genes=sorted(collected)
    raw=np.array([np.nanmedian(collected[g],axis=0) for g in genes])
    centers=np.nanmedian(raw,axis=0);centered=raw-centers
    changes=centered[:,2:]-centered[:,:2].mean(axis=1)[:,None]
    return {g:changes[i] for i,g in enumerate(genes) if np.isfinite(changes[i]).all()},dict(
        samples=samples,valid_probes=len(forward),mapped_genes=len(genes),sample_centers=centers.tolist(),probes=probes)


def issue(root,repo,backup):
    out=root/'kalkhof';out.mkdir(exist_ok=True)
    if (out/'issue.json').exists():raise ValueError('Forecast already issued')
    aliases=json.loads((root.parent/'2026-12-08-repeat-protein-16h-transfer/gene_identifiers.json').read_text())['symbols']
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        protein,protein_audit=munich(root,aliases,[0,10])
        _,historical,_=source_data(root,aliases)
        receiving,array_audit=read_receiving_array(root,aliases)
    source=sorted(g for g in set(protein)&set(historical) if np.isfinite(protein[g][1]).all() and np.isfinite(historical[g][1]).all())
    ids=sorted(set(source)&set(receiving));ix=np.searchsorted(source,ids)
    y=np.array([np.diff(protein[g][1])[0] for g in source])
    hist=np.array([historical[g][1][1:]-historical[g][1][0] for g in source])
    early=np.array([receiving[g] for g in ids]);anchor=y[ix]
    grid=[(abs(kinetic_response(hist,k,a)-y).mean(),k,a) for k in (.03,.06,.12,.25,.5,1.) for a in COUPLINGS]
    _,k,a=min(grid,key=lambda item:item[0]);f=kinetic_response(early,k,a)
    adjustment=f-kinetic_response(hist[ix],k,a)
    fields={'kinetic_adjusted':recipient_adjusted(anchor,hist[ix],early,k,a),'historical_protein':anchor,
            'no_change':np.zeros(len(ix)),'direct_rna4':early[:,1],'kinetic_only':f}
    for frac in (.25,.5,.75,1.25,1.5):
        fields['adjust_weight/'+str(frac)]=anchor+frac*adjustment
    for frac in (.25,.5,.75):
        fields['history_shrunk/'+str(frac)]=frac*anchor
    for name,est in estimators().items():
        est.fit(hist,y);pred=est.predict(early)
        fields[name]=pred
        fields['history_corrected/'+name]=anchor+pred-est.predict(hist[ix])
    field=out/'field.npz';np.savez_compressed(field,genes=np.array(ids),methods=np.array(list(fields)),forecast=np.column_stack(list(fields.values())),early=early,source_rna=hist[ix],source_protein=anchor)
    annotation=out/'receiver_mapping.json.gz';annotation.write_bytes(gzip.compress(json.dumps(array_audit).encode(),mtime=0))
    info=out/'details.json';info.write_text(json.dumps(dict(enrolled=len(ids),fitted=len(source),methods=list(fields),historical_kinetic=dict(k=k,a=a),
        receiving_rna_samples=array_audit['samples'],source_protein_days=protein_audit['days'],target_protein_data_decoded=0,forecast=digest(field),
        received_clocks=[0,0,2,4],outcome='intracellular protein day10/day0 SILAC',status='issued_without_endpoint'),indent=2)+'\n')
    files={'issue/field.npz':field,'issue/details.json':info,'issue/mapping.json.gz':annotation,'code/model.py':Path(__file__),'code/test.py':repo/'tests/test_repeat_adipocyte_kalkhof.py','code/plan.md':repo/'docs/repeat_adipocyte_kalkhof_plan.md'}
    for n in ('array_matrix.gz','kalkhof_gpl.gz','pxdetail.txt','workbook_provenance.json'):files['sources/'+n]=root/'source'/n
    files['sources/historical_release.json']=root/'forecasts/issue.json'
    receipt=protect(root,backup,'adipocyte_kalkhof_issue',files)
    record=dict(details=json.loads(info.read_text()),recovery=receipt)
    dest=repo/'results/repeat_adipocyte_kalkhof_issue.json';dest.write_text(json.dumps(record,indent=2)+'\n')
    (out/'issue.json').write_bytes(dest.read_bytes());print(record)
if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ('root','repo','backup'):cli.add_argument(name,type=Path)
    opt=cli.parse_args();issue(opt.root,opt.repo,opt.backup)
