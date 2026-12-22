"""Verify the original human rate table, regenerate identifiers and measure cross-study gains."""
from collections import Counter, defaultdict
import hashlib
import inspect
import io
import json
from pathlib import Path
import re
import sys

import numpy as np

from repeat_p21_barr_issue import remote
from repeat_turnover_arrested_rate import map_group
from repeat_turnover_external_data import digest
from repeat_turnover_multichemistry_fit import calibration_folds
from repeat_turnover_multichemistry_score import physical_target, verify_release
from repeat_turnover_source_stack import convex_weights
from repeat_turnover_sparse_source import save_json, save_npz


def original_rates(source, reference, stage):
    import xlrd

    book=source/'german_hela_1_pr101183k_si_002.xls'
    metadata=json.loads((source/'german_hela_1_supplement.json').read_text())
    if metadata['doi']!='10.1021/pr101183k.s002' or digest(book)!='5bd4fc7c40e9387f73834d762cfde5f80ad70672aafd2beb25fcefffab0c66ff':
        raise ValueError('Different published human cell workbook')
    if hashlib.md5(book.read_bytes()).hexdigest()!=metadata['files'][0]['computed_md5']:
        raise ValueError('Publisher file integrity differs')
    fasta=reference/'UP000005640_reviewed.fasta'
    declared=json.loads((reference/'UP000005640_reviewed.json').read_text())
    if digest(fasta)!=declared['uncompressed_sha256']:
        raise ValueError('Reference proteome changed')
    accessions={}
    with fasta.open() as stream:
        for line in stream:
            if line.startswith('>'):
                gene=re.search(r'\bGN=(\S+)',line)
                if gene:accessions[line.split('|')[1]]=gene.group(1).upper()
    genes=set(accessions.values());rows=xlrd.open_workbook(str(book),on_demand=True).sheet_by_name('HeLa')
    columns={name:j for j,name in enumerate(rows.row_values(0))}
    audit=[];rates=defaultdict(list);strict=defaultdict(list);n=Counter()
    for i in range(1,rows.nrows):
        record=rows.row_values(i)
        sym=record[columns['Gene Names']];acc=record[columns['Uniprot']]
        rate=record[columns['kdeg']];half=record[columns['half-life t1/2 in h']]
        unique=record[columns['Unique Peptides (seq)']]
        gene,complete=map_group(acc,sym,accessions,genes)
        if not isinstance(unique,(float,int)) or unique<2:reason='fewer_than_two_unique_peptides'
        elif not all(isinstance(z,(int,float)) and np.isfinite(z) and z>0 for z in (rate,half)):reason='nonpositive_or_missing_rate'
        elif gene is None:reason='ambiguous_or_unreviewed_locus'
        else:
            if not np.isclose(rate*half,np.log(2),rtol=5e-5,atol=1e-8):
                raise ValueError('Source half-life and rate disagree at row '+str(i+1))
            reason='retained';rates[gene].append(rate);strict[gene].append(complete)
        n[reason]+=1
        audit.append([i+1,acc,sym,gene,complete,reason])
    keys=sorted(rates)
    if rows.nrows!=4107 or not keys:
        raise ValueError('Unexpected receiving reference table')
    mapped=np.array([np.exp(np.median(np.log(rates[k]))) for k in keys])
    complete=np.array([all(strict[k]) for k in keys])
    file=stage/'human_rates.npz'
    save_npz(file,dict(ids=np.array(keys),rate=mapped,all_accessions_resolved=complete,groups=[len(rates[k]) for k in keys]))
    save_json(stage/'mapped_rows.json',dict(fields=['worksheet_row','uniprot','source_symbols','canonical_gene','all_mapped','status'],rows=audit))
    save_json(stage/'human_rates.json',dict(source=digest(book),metadata=digest(source/'german_hela_1_supplement.json'),fasta=digest(fasta),
        release=declared['release'],counts=dict(n),genes=len(keys),fully_mapped_genes=int(complete.sum()),
        assignments=digest(stage/'mapped_rows.json'),output=digest(file),species='Homo sapiens',worksheet='HeLa'))
    return dict(zip(keys,mapped,strict=True)),dict(zip(keys,complete,strict=True))


def review(root,post,source,reference,adapter):
    verify_release(root)
    stage=post/'protein_arrested_rate_development';stage.mkdir(exist_ok=True,parents=True)
    rate,strict=original_rates(source,reference,stage)
    earlier=post/'protein_conditional_development';archive=post/'protein_source_stack_development'
    solver=Path(__file__).with_name('repeat_turnover_arrested_rate.py')
    model='import numpy as np\nfrom scipy.optimize import minimize\n'+inspect.getsource(convex_weights)
    code="import sys,types\nm=types.ModuleType('repeat_turnover_source_stack')\nsys.modules[m.__name__]=m\nexec("+repr(model)+",m.__dict__)\n"+solver.read_text()
    reported=json.loads((root/'scores.json').read_text())
    final={}
    for site in ('colorado','padova','colorado_diff'):
        e=earlier/(site+'_packet.npz');a=archive/(site+'_forecast.npz')
        if digest(e)!=json.loads(e.with_suffix('.json').read_text())['packet'] or digest(a)!=json.loads(a.with_suffix('.json').read_text())['output']:
            raise ValueError('Earlier calibrated protein predictors changed')
        with np.load(e) as g,np.load(a) as s:
            ids=g['ids'];train=g['train_ids'];np.testing.assert_equal(ids,s['ids'])
            fit=np.column_stack([g['oof'],s['fold_sources']]);q=np.column_stack([g['prediction'],s['full_sources']])
            base=s['values'][:,s['names'].tolist().index('archive_stack')]
            train_rate=np.array([rate.get(k,np.nan) for k in train])
            query_rate=np.array([rate.get(k,np.nan) for k in ids])
            complete=np.array([strict.get(k,False) for k in ids])
            packet=stage/(site+'_packet.npz')
            save_npz(packet,dict(ids=ids,train_ids=train,folds=calibration_folds(train),oof=fit,query=q,target=g['cal_target'],
                                 fallback=base,train_rates=train_rate,query_rates=query_rate,strict=complete))
        issued=stage/(site+'_forecast.npz')
        if not issued.with_suffix('.json').exists():
            output=remote(adapter,code,packet.read_bytes())
            with np.load(io.BytesIO(output)) as b:
                np.testing.assert_equal(b['ids'],ids)
                if b['values'].shape!=(len(ids),7) or not np.isfinite(b['values']).all():raise ValueError('Incomplete external-rate predictions')
                np.testing.assert_equal(b['values'][~np.isfinite(query_rate)],np.repeat(base[~np.isfinite(query_rate),None],7,axis=1))
            issued.write_bytes(output);save_json(issued.with_suffix('.json'),dict(packet=digest(packet),source=digest(solver),
              original_rate_projection=digest(stage/'human_rates.npz'),original_sources=[digest(e),digest(a)],output=digest(issued),held_outcomes_in_fit=0))
        side=json.loads(issued.with_suffix('.json').read_text())
        if side['packet']!=digest(packet) or side['output']!=digest(issued) or side['source']!=digest(solver):
            raise ValueError('External-rate forecasts are unbound to their inputs')
        physical=root/(site+'_truth.npz')
        if digest(physical)!=reported['sites'][site]['truth_sha256']:
            raise ValueError('Historical receiver target changed')
        files=[root/'models'/(site+'_issued.npz')]+[p/(site+'_forecast.npz') for p in (earlier,archive,post/'protein_shared_frontier',post/'protein_disjoint_donor',stage)]
        names=[];values=[]
        for path in files:
            with np.load(path) as b:
                np.testing.assert_equal(b['ids'],ids);names.extend(b['names'].tolist());values.append(b['values'])
        if len(set(names))!=len(names):raise ValueError('Duplicate comparison name')
        bank=np.column_stack(values)
        with np.load(physical) as t:
            index=dict(zip(t['ids'],range(len(t['ids'])),strict=True));observed=t['late'][[index[k] for k in ids]]
            target=physical_target(observed,np.arange(observed.shape[1]))
        valid=np.isfinite(target);has=np.isfinite(query_rate);scopes={}
        for scope,mask in [('all',valid),('matched',valid&has),('all_mapped',valid&complete),('absent',valid&~has)]:
            if not mask.any():continue
            mae=dict(zip(names,np.abs(bank[mask]-target[mask,None]).mean(0).tolist(),strict=True))
            chosen='arrested_rate_stack';best=min((n for n in names if n!=chosen),key=mae.__getitem__)
            scopes[scope]=dict(observed=int(mask.sum()),mae=mae,strongest=best,rank=1+sum(v<mae[chosen]-1e-12 for v in mae.values()))
        with np.load(issued) as b:
            final[site]=dict(scopes=scopes,training=len(train),covered_training=int(b['covered_train']),
              issued=len(ids),covered_issued=int(b['covered_query']),site_rate_offset=float(b['local_rate_offset']),
              source_weight=float(b['weights'][-1]),field_size=len(names))
    save_json(stage/'comparison.json',dict(sites=final,external=digest(stage/'human_rates.json'),exploratory=True))


if __name__=='__main__':
    review(*(Path(p).resolve() for p in sys.argv[1:6]))
