"""Form a target-free joint-marker roster before allowing only its registered calibrator measurements."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import rankdata
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json,save_npz

FEATURES=['p53','pcna','pcna_foci','prb','dna','gh2ax','area']
SCHEMAS={'chapel_hill':('chapel_hill_control.csv',',','Unnamed: 0.1.1','p21 (nuc median)',['p53 (nuc median)','PCNA (nuc median)','PCNA foci','pRB (nuc median)','Int_Intg_DNA_nuc','pH2AX (nuc median)','Nuc area']),
         'zurich':('zurich_analysis_parameters_iterative_staining.txt','\t','Object ID','Mean Intensity p21',['Mean Intensity p53','Mean Intensity PCNA','PCNA foci  Counts','Mean Intensity pRB','Total Intensity DAPI1','Mean Intensity gH2AX','Area'])}


def order(site,ids):
    return sorted(range(len(ids)),key=lambda i:hashlib.sha256(f'87|{site}|{ids[i]}'.encode()).digest())


def table(folder,site):
    name,delimiter,identifier,y,columns=SCHEMAS[site];path=folder.parent/'sources_followup/barr_model/optical_sources'/name
    with path.open(encoding='utf-8-sig',newline='') as fp:
        reader=csv.DictReader(fp,delimiter=delimiter);reader.fieldnames=[s.strip() for s in reader.fieldnames]
        if len(set(reader.fieldnames))!=len(reader.fieldnames) or not set([identifier,y,*columns]).issubset(reader.fieldnames):raise ValueError((site,'schema'))
        yield from reader


def select_outcomes(rows,ids,identifier,target):
    selected=set(ids);observed={}
    for row in rows:
        key=row[identifier].strip()
        if key in selected:
            if key in observed:raise ValueError('Duplicate cell')
            try:observed[key]=float(row[target])
            except (TypeError,ValueError):observed[key]=np.nan
    if set(observed)!=selected:raise ValueError('Missing requested cell')
    return np.array([observed[i] for i in ids])


def extract(folder,site,mode):
    name,_,identifier,y,columns=SCHEMAS[site];root=folder.parent/'sources_followup/barr_model/optical_sources';source=root/name
    if site=='chapel_hill':
        meta=json.loads((root/'chapel_hill_control.json').read_text())
        if digest(source)!=meta['sha256'] or meta['md5']!='eb1415637e5507235b9d3197e7d322fa':raise ValueError('Different Chapel Hill deposition')
    else:
        meta=json.loads((root/'zurich_sources.json').read_text());rec=next(item for item in meta['files'] if 'parameters_iterative' in item[0])
        if hashlib.md5(source.read_bytes()).hexdigest()!=rec[2].split(':')[1]:raise ValueError('Different Zurich deposition')
    roster=folder/(site+'_roster.npz');metadata=roster.with_suffix('.json')
    if mode=='roster':
        ids=[];X=[];counts=0;fields=set();seen=set()
        for row in table(folder,site):
            counts+=1;key=row[identifier].strip()
            if key in seen:raise ValueError('Duplicate original object ID')
            seen.add(key)
            if site=='zurich':fields.add((row['Well'],row['Well Description'],row['Position']))
            try:features=[float(row[k]) for k in columns]
            except (TypeError,ValueError):continue
            if key and np.isfinite(features).all():ids.append(key);X.append(features)
        index=order(site,ids)[:1056];a=np.array(X)[index];ids=np.array(ids)[index];rank=(rankdata(a,method='average',axis=0)-.5)/len(a);roles=np.where(np.arange(len(ids))<32,'calibration','query')
        if len(ids)<=32:raise ValueError('Insufficient cells')
        save_npz(roster,dict(ids=ids,features=np.array(FEATURES),raw=a,x=rank,role=roles));save_json(metadata,dict(source=digest(source),plan=digest(folder/'registration.md'),columns=columns,target=y,deposited=counts,eligible=len(X),enrolled=len(ids),calibration=32,query=len(ids)-32,fields=sorted(fields),roster=digest(roster),p21_numeric_values_read=0));return
    certificate=json.loads(metadata.read_text())
    if certificate['source']!=digest(source) or certificate['roster']!=digest(roster):raise ValueError('Changed source or roster')
    if mode=='outcomes':
        issue=folder/'issue_manifest.json';restore=json.loads((folder/'issue_restore.json').read_text())
        if digest(issue)!=restore['issue_manifest']:raise ValueError('Unauthenticated forecasts')
    with np.load(roster) as b:all_ids=b['ids'];x=b['x'];is_cal=b['role']=='calibration'
    ids=all_ids[is_cal if mode=='calibration' else ~is_cal];values=select_outcomes(table(folder,site),ids,identifier,y)
    if mode=='calibration':
        keep=np.isfinite(values);train_ids=ids[keep];p=folder/(site+'_packet.npz');save_npz(p,dict(x=x[is_cal][keep],y=(rankdata(values[keep])-.5)/sum(keep),native=values[keep],train_ids=train_ids,q=x[~is_cal],ids=all_ids[~is_cal],features=np.array(FEATURES)));save_json(p.with_suffix('.json'),dict(packet=digest(p),roster=digest(roster),calibrators_read=len(ids),finite=int(sum(keep)),query_p21_read=0))
    else:save_npz(folder/(site+'_outcomes.npz'),dict(ids=ids,target=values,observed=np.isfinite(values)))


if __name__=='__main__':
    folder=Path(sys.argv[2]);mode=sys.argv[1]
    if mode not in ('roster','calibration','outcomes'):raise ValueError(mode)
    for site in SCHEMAS:extract(folder,site,mode)
