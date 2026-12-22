"""Issue a Leipzig RNA/protein forecast, then independently score the sealed Munich trajectories."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import re
import sys
import warnings
import zipfile

from lxml import etree
import numpy as np
from openpyxl import load_workbook
from openpyxl.utils import get_column_letter
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from repeat_p21_probability109_issue import checked
from repeat_turnover_early_retention_yale import estimators
from repeat_turnover_external_data import digest
from repeat_turnover_fibroblast134 import protect

NS='{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
HORIZONS=(10,12,14,20)
COUPLINGS=(0.,.25,.5,.75,1.,1.5,2.)


def select_columns(path,sheet,indices,first_row):
    """Project named clocks at XML level, before a numeric intensity can be decoded."""
    # Read only workbook metadata for the worksheet path. Numeric cells are
    # read below, restricted to the explicitly selected columns.
    meta=load_workbook(path,read_only=True,data_only=True)
    member=meta[sheet]._worksheet_path;meta.close()
    wanted={get_column_letter(column+1):i for i,column in enumerate(indices)}
    with zipfile.ZipFile(path) as book:
        strings=[]
        if 'xl/sharedStrings.xml' in book.namelist():
            with book.open('xl/sharedStrings.xml') as f:
                for _,node in etree.iterparse(f,events=('end',),tag=NS+'si'):
                    strings.append(''.join(n.text or '' for n in node.iter(NS+'t')))
                    node.clear()
                    while node.getprevious() is not None:del node.getparent()[0]
        with book.open(member) as f:
            for _,node in etree.iterparse(f,events=('end',),tag=NS+'row'):
                selected=[None]*len(indices)
                if int(node.get('r'))>=first_row:
                    for cell in node:
                        j=wanted.get(cell.get('r','').rstrip('0123456789'))
                        if j is None:continue
                        v=cell.findtext(NS+'v')
                        if cell.get('t')=='s' and v is not None:v=strings[int(v)]
                        elif cell.get('t')=='inlineStr':v=''.join(n.text or '' for n in cell.iter(NS+'t'))
                        selected[j]=v
                    if any(s is not None for s in selected):yield selected
                node.clear()
                while node.getprevious() is not None:del node.getparent()[0]


def locus(label,aliases):
    symbols=[k.strip() for k in re.split(r'[;,|/\s]+',str(label or '')) if k.strip()]
    resolved=set()
    for symbol in symbols:
        identities=aliases.get(symbol)
        if not identities or len(identities)!=1:return None
        resolved.update(identities)
    return next(iter(resolved)) if len(resolved)==1 else None


def normalize(values):
    return values - np.nanmedian(values,axis=0)


def load_panel(file,sheet,indices,start,aliases,days,reps,is_rna=False,linear=False):
    collected=defaultdict(list);accessions=defaultdict(set);counts=Counter()
    for identity,label,*raw in select_columns(file,sheet,indices,start):
        counts['source_rows']+=1
        g=locus(label,aliases)
        if not g or not identity:
            counts['ambiguous_or_unmapped_group']+=1;continue
        quantities=[]
        for value in raw:
            try:quantity=float(value)
            except (TypeError,ValueError):quantity=np.nan
            if linear:quantity=np.log2(quantity) if quantity>0 else np.nan
            quantities.append(quantity if np.isfinite(quantity) else np.nan)
        collected[g].append(quantities);accessions[g].add(str(identity).split('.')[0] if is_rna else str(identity))
    ids=sorted(g for g in collected if not is_rna or len(accessions[g])==1)
    counts['ambiguous_rna_symbols']=len(collected)-len(ids)
    counts['mapped_genes']=len(ids);counts['multiple_source_rows_same_locus']=sum(len(collected[g])>1 for g in ids)
    matrix=np.vstack([np.nanmedian(collected[g],axis=0) for g in ids])
    # Median centering uses the consistently mapped rows for this assay,
    # independently within each physical sample, before temporal comparisons.
    centers=np.nanmedian(matrix,axis=0);measured=normalize(matrix).reshape(len(ids),len(days),reps)
    medians=np.nanmedian(measured,axis=2);medians[np.isfinite(measured).sum(axis=2)<2]=np.nan
    measurements={g:(measured[i],medians[i]) for i,g in enumerate(ids)}
    return measurements,dict(rows=dict(counts),sample_centers=centers.tolist(),columns=indices,days=days,
                             identifiers={g:sorted(accessions[g]) for g in ids})


def source_data(root,aliases):
    proteome=root/'source/aldehoff_mmc3.xlsx';rna=root/'source/aldehoff_mmc4.xlsx'
    # S1 source metadata occupies rows 1–3. Samples are three protein or four
    # transcript replicates per clock. Skip RNA days 0.25, 1, 8 and 12 here.
    p,pm=load_panel(proteome,'Table S1',[0,1,*range(3,12)],4,aliases,[0,6,12],3)
    r,rm=load_panel(rna,'Table S1',[0,1,*range(3,7),*range(15,19),*range(19,23)],4,aliases,[0,2,4],4,is_rna=True)
    return p,r,dict(protein=pm,rna=rm)


def munich(root,aliases,days):
    native=root/'source/munich_proteomic_profiles.xlsx'
    w=load_workbook(native,read_only=True,data_only=True);header=list(next(w['Primary_data'].values));w.close()
    indices=[header.index('ProteinGroups'),header.index('Genes')]
    indices.extend(header.index(f'SGBS_D{d:02d}_{rep}') for d in days for rep in 'ABC')
    return load_panel(native,'Primary_data',indices,5,aliases,days,3,linear=True)


def kinetic(early_protein,early_rna,days,k,a,b):
    retention=np.exp(-k*days)
    log_equilibrium=(1+b)*early_protein+a*(early_rna-early_protein)
    return np.log2(retention*np.exp2(early_protein)+(1-retention)*np.exp2(log_equilibrium))


def issue(root,backup,repo):
    if (root/'held/measurement.npz').exists() or (root/'forecasts/issue.json').exists():raise ValueError('Forecast or held endpoint already exists')
    source_hash=json.loads((root/'source/workbook_provenance.json').read_text())
    for name in ('aldehoff_mmc3.xlsx','aldehoff_mmc4.xlsx','munich_proteomic_profiles.xlsx'):
        checked(root/'source'/name,source_hash[name]['sha256'])
    aliases=json.loads((root.parent/'2026-12-08-repeat-protein-16h-transfer/gene_identifiers.json').read_text())['symbols']
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning);p,r,audit=source_data(root,aliases);early,early_meta=munich(root,aliases,[0,6])
    training=sorted(g for g in set(p)&set(r) if np.isfinite(p[g][1]).all() and np.isfinite(r[g][1]).all())
    enrolled=sorted(g for g in set(training)&set(early) if np.isfinite(early[g][1]).all())
    if not enrolled:raise ValueError('No matched proteins')
    def matrix(genes,proteins):
        ips=np.array([proteins[g][1][:2] for g in genes]);rna=np.array([r[g][1] for g in genes])
        return np.column_stack((ips[:,1]-ips[:,0],ips[:,1],rna[:,1]-rna[:,0],rna[:,2]-rna[:,0],(rna[:,2]-rna[:,1])/2))
    dev=matrix(training,p);test=matrix(enrolled,early)
    actual=np.array([p[g][1][2]-p[g][1][0] for g in training]);p6=dev[:,0];r4=dev[:,3]
    losses=[]
    for k in (.03,.06,.12,.25,.5,1.):
        for b in (0.,.25,.5,1.,1.5,2.):
            for a in COUPLINGS:
                losses.append((float(abs(kinetic(p6,r4,6,k,a,b)-actual).mean()),k,a,b))
    # min with an explicit key preserves the registered enumeration on ties.
    _,k,a,b=min(losses,key=lambda row:row[0])
    _,k0,_,b0=min((row for row in losses if row[2]==0),key=lambda row:row[0])
    models={}
    for mask,columns in [('protein',[0,1]),('rna_protein',[0,1,2,3,4])]:
        algos=estimators();algos['ridge']=make_pipeline(StandardScaler(),Ridge(alpha=1.))
        for label,model in algos.items():
            models[mask+'/'+label]=(model.fit(dev[:,columns],actual-p6),columns)
    idx={g:i for i,g in enumerate(training)}
    source12=actual[[idx[g] for g in enrolled]];source6=p6[[idx[g] for g in enrolled]]
    pred=[];base=test[:,0];RNA=test[:,3]
    for day in HORIZONS:
        dt=day-6;scale=dt/6
        names={'kinetic_rna':kinetic(base,RNA,dt,k,a,b),'kinetic_matched_no_rna':kinetic(base,RNA,dt,k,0,b),
               'kinetic_fitted_no_rna':kinetic(base,RNA,dt,k0,0,b0),'carry_day6':base,'day0':np.zeros(len(base)),
               'own_slope':base+scale*base,'direct_rna':RNA,'source_day12_scaled':source6+scale*(source12-source6)}
        for w in (0.,.25,.5,.75,1.):
            names[f'source_change_weight/{w}']=base+scale*(w*(source12-source6)+(1-w)*base)
        for label,(fit,columns) in models.items():names[label]=base+scale*fit.predict(test[:,columns])
        pred.append(np.column_stack(list(names.values())))
    field=root/'forecasts/field.npz';np.savez_compressed(field,genes=np.array(enrolled),methods=np.array(list(names)),
               days=np.array(HORIZONS),values=np.stack(pred,axis=1),early=base,baseline=np.array([early[g][1][0] for g in enrolled]))
    audit['receiving_early']=early_meta
    source_audit=root/'early/normalization.json.gz';source_audit.write_bytes(gzip.compress(json.dumps(audit,separators=(',',':')).encode(),mtime=0))
    detail=root/'forecasts/details.json';info=dict(forecast=digest(field),source_files=source_hash,training=len(training),enrolled=len(enrolled),
           receiving_early_complete=sum(np.isfinite(v[1]).all() for v in early.values()).item(),methods=list(names),horizons=HORIZONS,kinetic=dict(k=k,a=a,b=b),protein_only=dict(k=k0,b=b0),
           source_training_mae=float(abs(kinetic(p6,r4,6,k,a,b)-actual).mean()),source_training_ablated_mae=float(abs(kinetic(p6,r4,6,k,0,b)-actual).mean()),
           late_receiving_protein_columns_decoded=0,source_rna_clocks=[0,2,4],receiving_protein_clocks=[0,6])
    detail.write_text(json.dumps(info,indent=2)+'\n')
    files={'issue/field.npz':field,'issue/details.json':detail,'early/normalization.json.gz':source_audit,
           'repo/plan.md':repo/'docs/repeat_adipocyte_rna_protein_plan.md','repo/program.py':Path(__file__),'repo/test.py':repo/'tests/test_repeat_adipocyte_rna_protein.py'}
    for n in source_hash:files['sources/'+n]=root/'source'/n
    receipt=protect(root,backup,'adipocyte_rna_protein_issue',files)
    (root/'forecasts/issue.json').write_text(json.dumps(receipt,indent=2)+'\n');print(info['training'],info['enrolled'],info['kinetic'],flush=True)


def score(root,backup,repo):
    receipt=json.loads((root/'forecasts/issue.json').read_text());store=Path(receipt['snapshot'])
    sys.path.insert(0,str(backup))
    from create_recovery import signer_fingerprint,verify_signed_receipt
    from repeat_turnover_early_retention_yale_score import panel
    verify_signed_receipt(store,signer_fingerprint(backup/'signing/recovery_ed25519.pub'))
    checked(store/'data/release.sha256',receipt['release']);info=json.loads((store/'data/issue/details.json').read_text())
    with np.load(checked(store/'data/issue/field.npz',info['forecast'])) as f:
        genes,methods,days,forecasts,baseline,landmark=f['genes'],f['methods'].tolist(),f['days'],f['values'],f['baseline'],f['early']
    aliases=json.loads((root.parent/'2026-12-08-repeat-protein-16h-transfer/gene_identifiers.json').read_text())['symbols']
    native=checked(root/'source/munich_proteomic_profiles.xlsx',info['source_files']['munich_proteomic_profiles.xlsx']['sha256'])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning);target,audit=munich(root,aliases,days.tolist())
    medians=np.array([target[g][1] if g in target else np.full(len(days),np.nan) for g in genes])-baseline[:,None]
    physical=np.stack([target[g][0] if g in target else np.full((len(days),3),np.nan) for g in genes])-baseline[:,None,None]
    out=root/'held/measurement.npz';np.savez_compressed(out,genes=genes,days=days,physical=physical,medians=medians)
    summaries={}
    for i,day in enumerate(days.tolist()):
        pred=forecasts[:,i];y=medians[:,i];observed=np.isfinite(y);p=pred[observed];truth=y[observed]
        scores=panel(y[:,None],pred[:,None,:],methods,4096)
        diagnostics={}
        future=truth-landmark[observed]
        for j,name in enumerate(methods):
            delta=p[:,j]-landmark[observed]
            # A zero forecast direction is counted as a tie, not as half a success.
            cor=spearmanr(delta,future).statistic if np.ptp(delta)>1e-12 else np.nan
            per=[]
            for rep in range(3):
                vals=physical[:,i,rep]
                valid=np.isfinite(vals)&observed
                per.append(dict(measured=int(valid.sum()),mae=float(abs(pred[valid,j]-vals[valid]).mean())))
            diagnostics[name]=dict(signed_error=float((p[:,j]-truth).mean()),future_spearman=float(cor) if np.isfinite(cor) else None,
                                   future_direction_agreement=float((np.sign(delta)==np.sign(future)).mean()),
                                   forecast_direction_ties=int((abs(delta)<1e-12).sum()),per_physical=per)
        summaries[day]=dict(scores=scores,diagnostics=diagnostics)
        print(day,scores['union'],scores['rank'],scores['strongest'],scores['gain'],flush=True)
    stats=dict(issue=receipt,forecast=info,source=digest(native),native=out.name,endpoint=digest(out),
               sample_centers=audit['sample_centers'],late_columns=audit['columns'],results=summaries)
    full=root/'held/scores.json';full.write_text(json.dumps(stats,indent=2,allow_nan=False)+'\n')
    output=repo/'results/repeat_adipocyte_rna_protein.json.gz';output.write_bytes(gzip.compress(full.read_bytes(),mtime=0))
    archive=protect(root,backup,'adipocyte_rna_protein_result',{'result/full.json':full,'result/measurements.npz':out,
                  'result/compact.json.gz':output,'issue/receipt.json':root/'forecasts/issue.json','repo/score.py':Path(__file__)})
    dest=repo/'results/repeat_adipocyte_rna_protein_recovery.json';dest.write_text(json.dumps(archive,indent=2)+'\n')
    (root/'held/result_recovery.json').write_bytes(dest.read_bytes())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=('issue','score'));p.add_argument('root',type=Path);p.add_argument('backup',type=Path);p.add_argument('repo',type=Path)
    opt=p.parse_args();{'issue':issue,'score':score}[opt.stage](opt.root,opt.backup,opt.repo)
