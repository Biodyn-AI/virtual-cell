"""Issue and score a frozen 24 h human adipogenesis contrast in an independent primary cohort."""
import argparse
import csv
import hashlib
from collections import defaultdict
import gzip
import json
from pathlib import Path
import re
import sys
import warnings
import zipfile

import numpy as np
from scipy.stats import spearmanr
from repeat_adipocyte_rna_protein import COUPLINGS,estimators,kinetic,load_panel,locus,select_columns
from repeat_p21_probability109_issue import checked
from repeat_turnover_early_retention_yale_score import panel
from repeat_turnover_external_data import digest
from repeat_turnover_fibroblast134 import protect


def contrast(technical):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        biological=np.nanmedian(technical,axis=2).reshape(len(technical),2,3)
        medians=np.nanmedian(biological,axis=2)
    medians[np.isfinite(biological).sum(axis=2)<2]=np.nan
    return medians[:,0]-medians[:,1]


def aliases(root):
    return json.loads((root.parent/'2026-12-08-repeat-protein-16h-transfer/gene_identifiers.json').read_text())['symbols']


def native_donor(root,mapping):
    """Read all protein groups from the independently archived Munich DIA export."""
    records=json.loads((root/'source/munich_early_pride_files.json').read_text())
    record=next(v for v in records if '66-windows1' in v['fileName'] and v['fileName'].endswith('_PG.csv'))
    file=root/'source'/record['fileName']
    if hashlib.sha1(file.read_bytes()).hexdigest()!=record['checksum']:raise ValueError('Munich source checksum mismatch')
    groups=defaultdict(list)
    with file.open() as stream:
        reader=csv.DictReader(stream)
        columns=[next(name for name in reader.fieldnames if f'_{h:02d}h-66w_{i}.' in name) for h in (0,4,12,24) for i in range(1,5)]
        for row in reader:
            gene=locus(row['PG.Genes'],mapping)
            if not gene or not row['PG.ProteinGroups']:continue
            groups[gene].append([positive_log(row[column]) for column in columns])
    keys=sorted(groups)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning);raw=np.stack([np.nanmedian(groups[g],axis=0) for g in keys])
        centers=np.nanmedian(raw,axis=0);byclock=(raw-centers).reshape(len(keys),4,4)
        medians=np.nanmedian(byclock,axis=2);medians[np.isfinite(byclock).sum(axis=2)<2]=np.nan
    return keys,medians[:,1:]-medians[:,0,None],centers,columns,file


def positive_log(value):
    """The Curitiba deposit stores real intensities as text, including scientific notation."""
    try:value=float(value)
    except (ValueError,TypeError):return np.nan
    return np.log2(value) if np.isfinite(value) and value>0 else np.nan


def issue(root,repo,backup,cohort='figure'):
    out=root/('curitiba' if cohort=='figure' else 'curitiba_all');out.mkdir(exist_ok=True)
    if (out/'issue.json').exists():raise ValueError('Forecast already issued')
    mapping=aliases(root);source=root/'source'
    early=source/'munich_sgbs_early_timepoints.xlsx'
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        rna,rna_audit=load_panel(source/'aldehoff_mmc4.xlsx','Table S1',[0,1,*range(3,11)],4,mapping,[0,.25],4,is_rna=True)
    if cohort=='unfiltered':
        keys,raw,shifts,columns,original=native_donor(root,mapping)
    else:
        pooled=defaultdict(list)
        columns=[41,42,27,31,35]
        for identity,label,*reported in select_columns(early,'S1C,D Early proteome',columns,2):
            gene=locus(label,mapping)
            if not gene or not identity:continue
            row=np.array([float(v) if v not in (None,'NaN','#N/A','') else np.nan for v in reported]);pooled[gene].append(row)
        keys=sorted(pooled)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning);raw=np.array([np.nanmedian(pooled[g],axis=0) for g in keys])
        shifts=np.nanmedian(raw,axis=0);raw-=shifts
    chosen=np.array([i for i,g in enumerate(keys) if np.isfinite(raw[i]).all() and g in rna and np.isfinite(rna[g][1]).all()])
    ids=np.array(keys)[chosen];p4,p12,p24=raw[chosen].T
    r6=np.array([np.diff(rna[g][1])[0] for g in ids]);features=np.column_stack([p4,p12,r6])
    trials=[(abs(kinetic(p12,r6,.5,k,a,b)-p24).mean(),k,a,b) for k in (.125,.25,.5,1.,2.,4.) for b in (0.,.25,.5,1.,1.5,2.) for a in COUPLINGS]
    _,k,a,b=min(trials,key=lambda v:v[0]);_,k0,_,b0=min((t for t in trials if t[2]==0),key=lambda v:v[0])
    fields={'kinetic_rna':kinetic(p12,r6,.5,k,a,b),'kinetic_matched_no_rna':kinetic(p12,r6,.5,k,0,b),
            'kinetic_fitted_no_rna':kinetic(p12,r6,.5,k0,0,b0),'no_change':np.zeros(len(ids)),
            'carry_12h':p12,'last_slope':p12+1.5*(p12-p4),'single_slope':2*p12,'direct_historical_rna':r6,
            'historical_day1':p24}
    for frac in (.25,.5,.75):fields['shrunk_historical_day1/'+str(frac)]=frac*p24
    for name,inds in [('protein',[0,1]),('rna_protein',[0,1,2])]:
        for algorithm,estimator in estimators().items():
            model=estimator.fit(features[:,inds],p24-p12);fields[name+'/'+algorithm]=p12+model.predict(features[:,inds])
    field=out/'field.npz';np.savez_compressed(field,genes=ids,methods=np.array(list(fields)),forecast=np.column_stack(list(fields.values())),p24=p24,early=features)
    info=out/'details.json';info.write_text(json.dumps(dict(enrolled=len(ids),methods=list(fields),kinetic=dict(rate=k,coupling=a,momentum=b),
           fitted_no_rna=dict(rate=k0,momentum=b0),source_published_contrast_columns=columns,source_protein_medians=shifts.tolist(),source_rna_days=rna_audit['days'],
           source_pride='PXD047412',receiving_24h_protein='PXD026299',curitiba_numeric_targets_accessed=0,forecast=digest(field),
           receiving_workbook_archive=digest(source/'curitiba_supplement.zip')),indent=2)+'\n')
    files={'issue/field.npz':field,'issue/details.json':info,'code/program.py':Path(__file__),'code/test.py':repo/'tests/test_repeat_adipocyte_curitiba.py','code/plan.md':repo/'docs/repeat_adipocyte_curitiba_plan.md'}
    for n in ('curitiba_workbook_provenance.json','munich_sgbs_early_timepoints.xlsx','curitiba_supplement.zip'):files['sources/'+n]=source/n
    files['sources/historical_rna_release.json']=root/'forecasts/issue.json'
    if cohort=='unfiltered':
        files['sources/'+original.name]=original;files['code/expansion.md']=repo/'docs/repeat_adipocyte_curitiba_full_proteome_plan.md'
    receipt=protect(root,backup,'adipocyte_curitiba_'+cohort+'_issue',files)
    (out/'issue.json').write_text(json.dumps(receipt,indent=2)+'\n');print(info.read_text(),flush=True)


def measurements(root,ids):
    sys.path.insert(0,str(root/'source/xlrd_vendor'))
    import xlrd
    with zipfile.ZipFile(root/'source/curitiba_supplement.zip') as archive:
        book=xlrd.open_workbook(file_contents=archive.read('Supplementary_Table3.xls'),on_demand=True)
    labels=book.sheet_by_name('Class Description')
    classes={str(int(labels.cell_value(i,0))):labels.cell_value(i,1) for i in range(1,labels.nrows)}
    if set(classes.values())!={'ADI','CT'}:raise ValueError('Unrecognized treatment classes')
    sheet=book.sheet_by_name('Proteins');header=sheet.row_values(0)
    mapping=aliases(root);mapped=defaultdict(list);counts=defaultdict(int)
    assays=('NIAF','XIC');indices=[]
    for measure in assays:
        metadata=[]
        for i,col in enumerate(header):
            if not col.startswith(measure+'\n'):continue
            category=classes[re.search(r'Label: (\d+)',col).group(1)]
            sample=re.search(r'BioRep: (\d+)',col).group(1)
            run=re.search(r'Sample\d+_(\d+)',col).group(1)
            metadata.append((category,sample,run,i))
        ordered=sorted(metadata)
        counts_by_sample={s:sum((c,b)==s for c,b,t,i in ordered) for s in {(c,b) for c,b,t,i in ordered}}
        if len(ordered)!=12 or len(counts_by_sample)!=6 or set(counts_by_sample.values())!={2}:raise ValueError('Unexpected physical layout')
        indices.extend(i for c,b,t,i in ordered)
    for i in range(1,sheet.nrows):
        identity=str(sheet.cell_value(i,0));desc=str(sheet.cell_value(i,header.index('Description')))
        gene=re.findall(r'\bGN=([^\s]+)',desc)
        if not identity or 'reverse' in identity.lower() or 'contaminant' in identity.lower() or 'OX=9606' not in desc or len(gene)!=1:continue
        key=locus(gene[0],mapping)
        if key is None:continue
        values=[]
        for col in indices:
            v=sheet.cell_value(i,col)
            values.append(positive_log(v))
        mapped[key].append(values)
    keys=sorted(mapped)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        matrix=np.array([np.nanmedian(mapped[key],axis=0) for key in keys]);centers=np.nanmedian(matrix,axis=0)
        matrix=(matrix-centers).reshape(len(keys),2,6,2);gene_index={g:i for i,g in enumerate(keys)}
        technical=np.full((len(ids),2,6,2),np.nan)
        for i,g in enumerate(ids):
            if g in gene_index:technical[i]=matrix[gene_index[g]]
        measured=np.column_stack([contrast(technical[:,i]) for i in range(2)])
    return measured,technical,dict(native_rows=sheet.nrows-1,mapped_loci=len(keys),multiple_same_locus=sum(len(rows)>1 for rows in mapped.values()),centers=centers.tolist(),classes=classes,order=[list(r[:3]) for r in ordered])


def score(root,repo,backup,cohort='figure'):
    out=root/('curitiba' if cohort=='figure' else 'curitiba_all');receipt=json.loads((out/'issue.json').read_text());store=Path(receipt['snapshot'])
    sys.path.insert(0,str(backup))
    from create_recovery import signer_fingerprint,verify_signed_receipt
    verify_signed_receipt(store,signer_fingerprint(backup/'signing/recovery_ed25519.pub'));checked(store/'data/release.sha256',receipt['release'])
    info=json.loads((store/'data/issue/details.json').read_text());checked(root/'source/curitiba_supplement.zip',info['receiving_workbook_archive'])
    with np.load(checked(store/'data/issue/field.npz',info['forecast'])) as f:
        ids,names,fore=f['genes'],f['methods'].tolist(),f['forecast']
    measurements_both,tech,design=measurements(root,ids)
    native=out/'endpoint.npz';np.savez_compressed(native,genes=ids,technical=tech,observations=measurements_both,assays=['NIAF','XIC'])
    scores={}
    for i,method in enumerate(('NIAF','XIC')):
        y=measurements_both[:,i];result=panel(y[:,None],fore[:,None,:],names,4096);valid=np.isfinite(y)
        side={}
        for j,key in enumerate(names):
            p=fore[valid,j];actual=y[valid]
            side[key]=dict(direction=float((np.sign(p)==np.sign(actual)).mean()),spearman=float(spearmanr(p,actual).statistic) if np.ptp(p)>0 else None,bias=float((p-actual).mean()))
        scores[method]=dict(primary=result,diagnostics=side)
    prestudy={'PLEC','SPTAN1','SGTA','FKBP5','UBE3C','PITHD1','EPPK1','SPTBN2'}
    # The forecast uses the reference identifiers carried in the same human alias map.
    named=set().union(*(set(aliases(root).get(g,[])) for g in prestudy))
    sensitivity=panel(np.where(np.isin(ids,list(named)),np.nan,measurements_both[:,0])[:,None],fore[:,None,:],names,0)
    full=dict(issue=receipt,forecast=info,design=design,endpoint=digest(native),scores=scores,screened_gene_sensitivity=sensitivity)
    dest=out/'scores.json';dest.write_text(json.dumps(full,indent=2,allow_nan=False)+'\n')
    stem='repeat_adipocyte_curitiba' if cohort=='figure' else 'repeat_adipocyte_curitiba_all'
    compact=repo/'results'/(stem+'.json.gz');compact.write_bytes(gzip.compress(dest.read_bytes(),mtime=0))
    archive=protect(root,backup,'adipocyte_curitiba_'+cohort+'_result',{'result/full.json':dest,'result/measurements.npz':native,'issue/receipt.json':out/'issue.json','repo/score.py':Path(__file__),'result/compact.json.gz':compact})
    record=repo/'results'/(stem+'_recovery.json');record.write_text(json.dumps(archive,indent=2)+'\n');(out/'result_recovery.json').write_bytes(record.read_bytes())
    for method,s in scores.items():
        p=s['primary'];print(method,p['union'],p['rank'],p['strongest'],p['pooled_mae'][names[0]],p['gain'],flush=True)
if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('stage',choices=('issue','score'))
    for arg in ('root','repo','backup'):cli.add_argument(arg,type=Path)
    cli.add_argument('--cohort',choices=['figure','unfiltered'],default='figure')
    opt=cli.parse_args();{'issue':issue,'score':score}[opt.stage](opt.root,opt.repo,opt.backup,opt.cohort)
