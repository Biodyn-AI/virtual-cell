"""Blind transfer of the fixed 4-to-12-hour kinetic rule to the Ghent Jurkat experiment."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
from statistics import median
import sys
import warnings
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
from openpyxl import load_workbook
from openpyxl.utils import get_column_letter
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

from repeat_p21_probability109_issue import checked
from repeat_turnover_early_retention_yale import WEIGHTS, estimators, features, kinetic
from repeat_turnover_early_retention_yale_score import panel
from repeat_turnover_external_data import digest
from repeat_turnover_fibroblast134 import protect


def ratios(path, genes, aliases, hours, pair=False):
    """Project only the requested numeric columns from native workbook XML."""
    wb=load_workbook(path,read_only=True,data_only=True)
    sheet=wb['Table EV1A'];header=list(next(sheet.values));member=sheet._worksheet_path;wb.close()
    fields=['Sequence','Accession','Start']+[f'{prefix}.{h}h' for h in hours for prefix in (('ML','HL') if pair else ('HM',))]
    project={get_column_letter(header.index(name)+1):name for name in fields}
    per_sequence=defaultdict(list);ownership=defaultdict(set);enrolled=set(genes)
    with zipfile.ZipFile(path) as archive:
        strings=[]
        if 'xl/sharedStrings.xml' in archive.namelist():
            strings=[''.join(t.text or '' for t in s.iterfind('.//{*}t')) for s in ET.fromstring(archive.read('xl/sharedStrings.xml'))]
        with archive.open(member) as source:
            for _,row in ET.iterparse(source,events=('end',)):
                if not row.tag.endswith('}row'):continue
                if row.get('r')=='1':row.clear();continue
                selected={}
                for c in row:
                    field=project.get(c.get('r','').rstrip('0123456789'))
                    if field is None:continue
                    value=c.findtext('{*}v')
                    if c.get('t')=='s' and value is not None:value=strings[int(value)]
                    if c.get('t')=='inlineStr':value=''.join(t.text or '' for t in c.iterfind('.//{*}t'))
                    selected[field]=value
                row.clear()
                sequence=selected.get('Sequence')
                if not sequence:continue
                gene=aliases.get(str(selected.get('Accession')).split('-')[0]);ownership[sequence].add(gene)
                if gene not in enrolled or selected.get('Start') not in ('1','2'):continue
                fractions=[]
                for h in hours:
                    try:
                        if pair:
                            old=float(selected[f'ML.{h}h']);new=float(selected[f'HL.{h}h'])
                        else:
                            old=1.;new=float(selected[f'HM.{h}h'])
                        value=old/(old+new) if old>0 and new>0 and np.isfinite(old+new) else np.nan
                    except (ValueError,TypeError,KeyError):value=np.nan
                    fractions.append(value)
                per_sequence[sequence].append(fractions)
    by_gene=defaultdict(list)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        for sequence,values in per_sequence.items():
            assignments=ownership[sequence]
            if len(assignments)==1:by_gene[next(iter(assignments))].append(np.nanmedian(values,axis=0))
        output=np.full((len(genes),len(hours)),np.nan)
        for i,g in enumerate(genes):
            if g in by_gene:output[i]=np.nanmedian(by_gene[g],axis=0)
    return output


def context(root):
    studies=root.parent; ph=studies/'2026-12-08-repeat-fibroblast-protein132'
    source=checked(ph/'forecasts.npz','3a7b39ed8dddd75555e65f8ff671e3472169afb04764760d49134b3ca4e2d7fe')
    with np.load(source) as f:genes,bank,names=f['ids'],f['values'],f['names'].tolist()
    aliases=json.loads((studies/'2026-12-08-repeat-protein-16h-transfer/gene_identifiers.json').read_text())['accessions']
    return ph,genes,bank,names,aliases


def issue(root,backup,repo):
    if (root/'forecasts/issue.json').exists() or (root/'held/measurement.npz').exists():raise ValueError('The Ghent field or endpoint already exists')
    ph,genes,bank,names,aliases=context(root)
    yale=root.parent/'2026-12-14-fibroblast-early-retention'
    native=root/'source/table_ev1.xlsx';pre=ratios(native,genes,aliases,(4,12))
    early=root/'early/ghent.npz';np.savez_compressed(early,genes=genes,fractions=pre)
    first,latest=pre.T
    preds={'nominee/recent_rate':kinetic(first,latest,12,1.,bank[:,0])}
    local=kinetic(first,latest,12,0,np.full(len(genes),np.nan))
    for j,name in enumerate(names):
        preds['historical/'+name]=bank[:,j]
        preds['global_shift/'+name]=np.clip(bank[:,j]+np.nanmedian(local-bank[:,j]),0,1)
    preds['persistence']=np.where(np.isfinite(latest),latest,np.where(np.isfinite(first),first,bank[:,0]))
    for w in WEIGHTS[:-1]:preds[f'rate_weight/{w}']=kinetic(first,latest,12,w,bank[:,0])
    x=features(first,latest,12,bank,names)
    with np.load(yale/'early/philadelphia.npz') as e,np.load(ph/'outcomes/philadelphia.npz') as t:
        np.testing.assert_equal(e['genes'],genes);np.testing.assert_equal(t['ids'],genes)
        ph_x=features(e['h4'],e['h10'],10,bank,names);ph_y=t['measured'][:,0]
    with np.load(yale/'early/yale.npz') as e,np.load(yale/'held/measurement.npz') as t:
        np.testing.assert_equal(e['genes'],genes);np.testing.assert_equal(t['genes'],genes)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning);ym=np.nanmedian(e['values'],axis=2)
        y_x=np.concatenate([features(ym[:,i,0],ym[:,i,1],12,bank,names) for i in range(2)])
        y_y=t['by_line'].T.reshape(-1)
    for training,matrix,outcome in [('philadelphia',ph_x,ph_y),('yale',y_x,y_y),('pooled',np.vstack((ph_x,y_x)),np.r_[ph_y,y_y])]:
        valid=np.isfinite(outcome)
        for label,model in estimators().items():
            fitted=make_pipeline(SimpleImputer(strategy='median'),model).fit(matrix[valid],outcome[valid])
            preds[training+'/'+label]=fitted.predict(x).clip(0,1)
    for label in estimators():preds['ensemble/'+label]=(preds['philadelphia/'+label]+preds['yale/'+label])/2
    field=root/'forecasts/field.npz'
    np.savez_compressed(field,genes=genes,names=np.array(list(preds)),values=np.column_stack(list(preds.values())))
    note=dict(source=digest(native),forecast=digest(field),early=digest(early),genes=len(genes),methods=len(preds),early_coverage=np.isfinite(pre).sum(0).tolist(),
              both_early=int(np.isfinite(pre).all(1).sum()),numeric_ghent_24h_outcomes_examined=0)
    details=root/'forecasts/details.json';details.write_text(json.dumps(note,indent=2)+'\n')
    files={'issue/details.json':details,'issue/field.npz':field,'issue/early.npz':early,'source/table_ev1.xlsx':native,
           'repo/plan.md':repo/'docs/repeat_turnover_ghent_recent_slope_plan.md','repo/program.py':Path(__file__),'repo/test.py':repo/'tests/test_repeat_turnover_ghent_recent_slope.py'}
    archive=protect(root,backup,'ghent_recent_slope_issue',files)
    (root/'forecasts/issue.json').write_text(json.dumps(archive,indent=2)+'\n')
    print(note,flush=True)


def score(root,backup,repo):
    issue_record=json.loads((root/'forecasts/issue.json').read_text());saved=Path(issue_record['snapshot'])
    sys.path.insert(0,str(backup))
    from create_recovery import signer_fingerprint,verify_signed_receipt
    verify_signed_receipt(saved,signer_fingerprint(backup/'signing/recovery_ed25519.pub'))
    checked(saved/'data/release.sha256',issue_record['release']);info=json.loads((saved/'data/issue/details.json').read_text())
    _,genes,_,_,aliases=context(root)
    with np.load(checked(root/'forecasts/field.npz',info['forecast'])) as o:
        np.testing.assert_equal(o['genes'],genes);names=o['names'].tolist();pred=o['values'][:,None,:]
    with np.load(checked(root/'early/ghent.npz',info['early'])) as e:complete=np.isfinite(e['fractions']).all(axis=1)
    native=checked(root/'source/table_ev1.xlsx',info['source'])
    observed=ratios(native,genes,aliases,(24,));comparison=ratios(native,genes,aliases,(24,),pair=True)
    raw=root/'held/measurement.npz';np.savez_compressed(raw,genes=genes,hm=observed,pair=comparison)
    shared=np.isfinite(observed[:,0]+comparison[:,0])
    report=dict(issue=issue_record,forecast=info,endpoint=digest(raw),primary=panel(observed,pred,names,4096),
                both_early=panel(observed[complete],pred[complete],names,4096),
                alternative_pair=panel(comparison,pred,names,4096), assay_common=int(shared.sum()),
                assay_median_abs_diff=float(np.median(abs(observed[shared,0]-comparison[shared,0]))))
    full=root/'held/scores.json';full.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    out=repo/'results/repeat_turnover_ghent_recent_slope.json.gz';out.write_bytes(gzip.compress(full.read_bytes(),mtime=0))
    archive=protect(root,backup,'ghent_recent_slope_result',{'result/scores.json':full,'result/observation.npz':raw,'result/full.json.gz':out,'issue/receipt.json':root/'forecasts/issue.json','repo/score.py':Path(__file__)})
    dest=repo/'results/repeat_turnover_ghent_recent_slope_recovery.json';dest.write_text(json.dumps(archive,indent=2)+'\n')
    (root/'held/result_recovery.json').write_bytes(dest.read_bytes())
    for name in ('primary','both_early','alternative_pair'):
        row=report[name];print(name,row['union'],row['rank'],row['strongest'],row['gain'],flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=('issue','score'));p.add_argument('root',type=Path);p.add_argument('backup',type=Path);p.add_argument('repo',type=Path)
    args=p.parse_args();{'issue':issue,'score':score}[args.stage](args.root,args.backup,args.repo)
