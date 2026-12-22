"""Audit 19Q3 measured-line overlap with the two independent Sanger assay rosters."""
import argparse
from collections import defaultdict,deque
import csv
import json
from pathlib import Path
import re
import numpy as np
from pancrispr_independent import alias_key,archive_hash,read_json
from pancrispr_independent_score import best_gap
from audit_pancrispr_reserve import assay_ids


def csv_rows(p):
    with p.open() as f:return list(csv.DictReader(f))


def records(p):
    dd=read_json(p);keys=set().union(*(set(d) for d in dd.values()))
    return [{field:values.get(i) for field,values in dd.items()} for i in keys]


def norm(field,value):
    raw=alias_key('CellLineName' if field=='name' else field,value)
    if field=='cosmic':return raw.removesuffix('.0') if raw not in ('0','0.0') else ''
    if field=='rrid':
        found=re.search(r'CVCL[_-]?[A-Z0-9]+',raw)
        return re.sub('[^0-9A-Z]','',found[0]) if found else ''
    return raw


def run(root):
    a=root/'analyses';s=root/'source-archives';m=s/'2026-12-05-broad-organoid-cohort-metadata';src=s/'2026-12-05-pancrispr-reserve';q=s/'2026-12-05-pancrispr-second'
    release=src/'19q3_Achilles_replicate_map.csv';rep=csv_rows(release)
    controls=[r for r in rep if not r['DepMap_ID']]
    if any('pdna' not in r['replicate_ID'].lower() for r in controls):raise ValueError('Unmapped human assay in 19Q3')
    measured={r['DepMap_ID'] for r in rep if r['DepMap_ID']}
    if not all(re.fullmatch(r'ACH-[0-9]+',model) for model in measured):raise ValueError('Malformed 19Q3 model id')
    q4=s/'2026-12-05-pancrispr-landmark'/'19q4_Achilles_gene_effect.csv';measured_q4=assay_ids(q4)
    archive_paths=[src/'19q3_sample_info.csv',q/'19q4_sample_info.csv',m/'23q2-Model.csv',s/'organoid-fitness-published/depmap24q4/Model.csv',m/'depmap_model_metadata.json',m/'model_alias_metadata.json',a/'2026-11-30-fitness-transfer/models.csv',m/'sanger_passport_to_current_broad_patient.csv',release]
    graph=defaultdict(list)
    def edge(key,field,val,source,weak=False):
        if not key[1]:return
        txt=norm(field,val)
        if not txt:return
        other=(field,txt)
        if other!=key:graph[key].append((other,source,weak));graph[other].append((key,source,weak))
    for path in archive_paths[:2]:
        for r in csv_rows(path):
            key=('broad',r['DepMap_ID'])
            for col in ('stripped_cell_line_name','CCLE Name','CCLE_Name'):edge(key,'name',r.get(col),path.name)
            for col,field in [('Sanger_model_ID','sanger'),('COSMIC_ID','cosmic'),('RRID','rrid')]:edge(key,field,r.get(col),path.name)
            for x in re.split('[;/|,]',r.get('alias','')):edge(key,'name',x,path.name+' synonym',True)
    for path in archive_paths[2:6]:
        for r in csv_rows(path) if path.suffix=='.csv' else records(path):
            key=('broad',r['ModelID'])
            for col in ('CellLineName','StrippedCellLineName','CCLEName'):edge(key,'name',r.get(col),path.name)
            for col,field in [('SangerModelID','sanger'),('PatientID','broad-donor'),('COSMIC','cosmic'),('COSMICID','cosmic'),('RRID','rrid'),('HCMIID','hcmi'),('WTSIMasterCellID','wtsi')]:
                edge(key,field,r.get(col),path.name)
    for r in csv_rows(archive_paths[6]):
        key=('sanger',r['model_id'])
        for col,field in [('patient_id','sanger-donor'),('model_name','name'),('CCLE_ID','name'),('BROAD_ID','broad'),('COSMIC_ID','cosmic'),('RRID','rrid')]:
            for token in re.split('[,;|]',r.get(col,'')):edge(key,field,token,'Sanger Passport '+col)
        for token in re.split('[,;|]',r['synonyms']):edge(key,'name',token,'Sanger Passport synonym',True)
    for r in csv_rows(archive_paths[7]):edge(('sanger-donor',r['SangerPatientID']),'broad-donor',r['PatientID'],'published Passport donor mapping')
    rosters={}
    for cohort in ('2026-12-05-fresh-sanger-ky','2026-12-05-fresh-sanger-avana'):
        roster_path=a/cohort/'roster_seal.json';archive_paths.append(roster_path)
        registered=read_json(roster_path)['primary'];rosters[cohort]=registered
        for row in registered:
            if ('sanger-donor',row['sp']) not in graph or ('sanger',row['sid']) not in graph:
                raise ValueError(f'Unresolved Passport patient or model in {cohort}')
            edge(('sanger-donor',row['sp']),'sanger',row['sid'],'frozen roster')
            for broad in row.get('broad_family',[row.get('broad')]):
                edge(('sanger',row['sid']),'broad',broad,'frozen roster')
    def connect(allow_weak):
        walk=deque(sorted(('broad',gid) for gid in measured));prior={k:None for k in walk}
        while walk:
            node=walk.popleft()
            for nxt,source,weak in sorted(graph.get(node,[])):
                if nxt not in prior and (allow_weak or not weak):prior[nxt]=(node,source);walk.append(nxt)
        return prior
    exact=connect(False);aliases=connect(True)
    def path_to(prior,sp):
        trace=[];node=('sanger-donor',sp)
        while prior[node] is not None:
            parent,source=prior[node];trace.append(dict(node=list(node),source=source));node=parent
        trace.append(dict(node=list(node)));return trace
    report={}
    for cohort,registered in rosters.items():
        flagged=[]
        for rec in registered:
            sp=rec['sp'];key=('sanger-donor',sp)
            if key not in aliases:continue
            direct=set(rec.get('broad_family',[rec.get('broad')]))&measured
            strong=key in exact;trace=path_to(exact if strong else aliases,sp)
            flagged.append(dict(patient=sp,sid=rec['sid'],cell=rec['cell'],registered_direct_ids=sorted(direct),requires_synonym=not strong,shortest_path=trace))
        report[cohort]=dict(donors=len(registered),direct=sum(bool(v['registered_direct_ids']) for v in flagged),
                            stable_or_primary_name=sum(not v['requires_synonym'] for v in flagged),all_aliases=len(flagged),flagged=flagged)
    out=a/'2026-12-05-fresh-sanger-ky'/'19q3_provenance_audit.json'
    result=dict(source_rows=len(rep),plasmid_controls=len(controls),source_replicates=len(rep)-len(controls),source_models=len(measured),measured_19q4=len(measured_q4),models_in_both_releases=len(measured&measured_q4),models_only_19q3=sorted(measured-measured_q4),source_files={str(p.relative_to(root)):archive_hash(p) for p in archive_paths+[q4]},cohorts=report)
    for key,summary in report.items():
        bad={q['patient'] for q in summary['flagged']};strong={q['patient'] for q in summary['flagged'] if not q['requires_synonym']}
        if not bad:
            summary['score_sensitivity']={'status':'Zero flagged donors. The original patient-level scores and confidence intervals apply.'}
            continue
        coverage={}
        for path in sorted((a/key).glob('scores_*.json')):
            j=read_json(path);axes=j['donors'];metrics=j['methods'];results={}
            for name,pool in [('remove_all_flagged',bad),('remove_stable_or_primary_names',strong)]:
                include=~np.isin(axes,list(pool));remaining=np.array(axes)[include]
                if not include.any():results[name]=dict(donors_left=0);continue
                loss={n:np.asarray(v['donor_mae'])[include] for n,v in metrics.items()};champ=min(loss,key=lambda k:loss[k].mean())
                draws=np.random.default_rng(81572).integers(len(remaining),size=(10000,len(remaining)));by_model={}
                for n in ('joint_quartiles','joint_pooled','local_quartiles'):
                    if n in loss:by_model[n]=best_gap(loss,n,[q for q in loss if q!=n],draws)
                results[name]=dict(donors_left=len(remaining),donors=remaining.tolist(),genes=j['genes'],mae={n:float(v.mean()) for n,v in loss.items()},donor_mae={n:v.tolist() for n,v in loss.items()},best=champ,paired=by_model)
            coverage[path.stem]=results
        summary['score_sensitivity']=coverage
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print({k:{n:v[n] for n in ('donors','direct','stable_or_primary_name','all_aliases')} for k,v in report.items()},flush=True)
    for k,v in report.items():
        for f in v['flagged']:print(k,f['cell'],f['patient'],' -> '.join(':'.join(h['node']) for h in f['shortest_path']))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);args=p.parse_args();run(args.root)
