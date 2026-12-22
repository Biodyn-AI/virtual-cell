"""Independent, metadata-only reconstruction of eligible L200 screens and historical target coverage."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import zipfile

import numpy as np

STUDY='2026-12-05-pancrispr-landmark'


def entrez(name):
    tag=re.search(r'\((\d+)\)\s*(?:\[CERES\])?$',name)
    if tag is None:raise ValueError(name)
    return tag.group(1)


def unique_patients(rows,excluded):
    selected={}
    for screen,patient in sorted(rows):
        if patient and patient not in excluded:selected.setdefault(patient,screen)
    return selected


def alias_key(field,value):
    text=str(value or '').strip().upper()
    if text in ('','NAN','N/A','NA','UNKNOWN','NONE','-'):return ''
    if field in ('CellLineName','StrippedCellLineName','CCLEName'):return re.sub('[^A-Z0-9]','',text)
    return text


def archive_hash(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''):h.update(chunk)
    return h.hexdigest()


def read_json(p):return json.loads(p.read_text())


def screen_roster(root):
    s=root/'source-archives';m=s/'2026-12-05-broad-organoid-cohort-metadata';k=s/'2026-12-05-broad-nextgen-index';old=s/'organoid-fitness-published/depmap24q4';a=root/'analyses';
    models=read_json(m/'depmap_model_metadata.json');screens=read_json(m/'screen_metadata.json');conditions=read_json(m/'modelcondition_metadata.json');aliases=read_json(m/'model_alias_metadata.json')
    prior_models=set();prior_patients=set();old_names=defaultdict(set)
    for src in (old/'Model.csv',m/'23q2-Model.csv'):
        for row in csv.DictReader(src.open()):
            prior_models.add(row['ModelID']);prior_patients.add(row['PatientID'])
            for field in ('CellLineName','StrippedCellLineName','CCLEName','SangerModelID','RRID','WTSIMasterCellID','HCMIID'):
                value=alias_key(field,row.get(field));
                if value:old_names[(field,value)].add(row['ModelID'])
    for source in (k/'manuscript_433_control_screens.json',k/'manuscript_94_screens.json'):
        prior_models.update(row['ModelID'] for row in read_json(source))
    prior_models.update(row['ModelID'] for row in csv.DictReader((a/'2026-12-05-organoid-adherent-transfer/roster.csv').open()))
    with np.load(a/'2026-11-30-organoid-assay/priors.npz') as z:
        historical_lines=z['line_ids'].tolist();prior_models.update(historical_lines);passport=set(z['org_patients'])
    with np.load(a/'2026-11-30-organoid-fitness/org_inputs.npz') as z:passport.update(z['patient'])
    for row in csv.DictReader((m/'sanger_passport_to_current_broad_patient.csv').open()):
        if row['SangerPatientID'] in passport:prior_patients.add(row['PatientID'])
    prior_patients.update(models['PatientID'].get(x) for x in prior_models);prior_patients.discard(None);prior_patients.discard('')
    eligible=[];releases={row['id'] for row in read_json(k/'screen-samples.json')};reasons=Counter()
    for screen in sorted(releases):
        model=screens['ModelID'].get(screen);cond=screens['ModelConditionID'].get(screen);patient=models['PatientID'].get(model)
        status=[('fails QC',screens['QCStatus'].get(screen)!='PASS' or screens['CanInclude'].get(screen)!='True'),
                ('not a cell line',models['ModelType'].get(model)!='Cell Line'),('engineered',models['EngineeredModel'].get(model) is not None),
                ('prior screen treatment',conditions['PrescreenTreatmentDrug'].get(cond) is not None),('undocumented patient',not patient),
                ('exposed model or donor',model in prior_models or patient in prior_patients)]
        reason=next((k for k,v in status if v),None)
        if reason:reasons[reason]+=1
        else:eligible.append((screen,patient))
    selected=unique_patients(eligible,prior_patients);registered={row['PatientID']:row['ScreenID'] for row in csv.DictReader((a/STUDY/'roster.csv').open())}
    if selected!=registered:raise ValueError({'missing':sorted(set(selected.items())-set(registered.items())),'unexpected':sorted(set(registered.items())-set(selected.items()))})
    collisions=[]
    for patient,screen in selected.items():
        model=screens['ModelID'][screen]
        for field in ('CellLineName','StrippedCellLineName','CCLEName','SangerModelID','RRID','WTSIMasterCellID','HCMIID'):
            value=alias_key(field,aliases.get(field,models.get(field,{})).get(model))
            if value and old_names.get((field,value)):
                collisions.append(dict(patient=patient,screen=screen,model=model,field=field,value=value,prior_models=sorted(old_names[(field,value)])))
    report=dict(released=len(releases),eligible_screens=len(eligible),unique_donors=len(selected),removal_counts=dict(reasons),
                donor_to_screen=selected,alias_collisions=collisions,earlier_model_ids=len(prior_models),earlier_mapped_patients=len(prior_patients),
                tissue=Counter(models['OncotreeLineage'][screens['ModelID'][sc]] for sc in selected.values()))
    return report,historical_lines,models['PatientID']


def official_matrix(folder,screens,genes):
    # Rebuild directly from labeled official JSON. Verify storage hashes and fetch
    # only already archived blocks containing this exact requested feature axis.
    request=read_json(folder/'requests.json')
    if set(request['samples'])!=set(screens):raise ValueError('Different receiving screens')
    positions={gene:i for i,gene in enumerate(genes)}
    cells=np.full((len(screens),len(genes)),np.nan,dtype='f8');seen=set();screen_ids=set(screens)
    for block in request['blocks']:
        path=folder/block['name']
        if archive_hash(path)!=block['sha256']:raise ValueError('Official response checksum mismatch')
        with gzip.open(path,'rt') as stream:values=json.load(stream)
        if 'request_sha256' in block:
            first,count=map(int,block['name'].split('_')[:2])
            requested=list(genes[first:first+count])
            if set(values)!=set(requested):raise ValueError('Official response differs from the frozen target block')
            body=dict(samples=request['samples'],sample_identifier='id',features=requested,feature_identifier='id')
            encoded=json.dumps(body,sort_keys=True,separators=(',',':')).encode()
            if hashlib.sha256(encoded).hexdigest()!=block['request_sha256']:raise ValueError('Frozen gene request hash mismatch')
        if seen.intersection(values) or not set(values)<=set(positions):raise ValueError('Unexpected or duplicate official target')
        seen.update(values)
        for gene,by_screen in values.items():
            if set(by_screen)!=screen_ids:raise ValueError('Different screen IDs on an official response')
            cells[:,positions[gene]]=[by_screen[screen] for screen in screens]
    if seen!=set(genes):raise ValueError('Official gene missing')
    return cells,np.isfinite(cells)


def target_roster(root,lines,patient_map):
    s=root/'source-archives';a=root/'analyses'/STUDY;old=s/'organoid-fitness-published/depmap24q4';auth=s/STUDY;release=s/'2026-12-05-broad-nextgen-index';
    assay_ids={r['id'] for r in read_json(release/'screen-features.json')};author_full=[entrez(r['feature']) for r in csv.DictReader((auth/'L200_landmark_genes.csv').open())]; assert len(set(author_full))==len(author_full)==200
    # Stream individual historical rows. Presence for a donor is the union across their cell lines.
    old_file=old/'CRISPRGeneEffect.csv';ids=set(lines);per_patient={};numbers=defaultdict(list);found=set()
    with old_file.open() as f:
        reader=csv.reader(f);names=next(reader)[1:];hist_ids=list(map(entrez,names));assert len(set(hist_ids))==len(names)
        for row in reader:
            model=row[0]
            if model not in ids:continue
            patient=patient_map[model]
            values=np.array([v if v not in ('','NA') else 'nan' for v in row[1:]],dtype='f4')
            present=np.isfinite(values);numbers[patient].append(values)
            if patient in per_patient:per_patient[patient]|=present
            else:per_patient[patient]=present
            found.add(model)
    if found!=ids:raise ValueError('Historical line missing')
    coverage=np.sum(list(per_patient.values()),axis=0);syms=[v.rsplit(' (',1)[0] for v in names];symbol_counts=Counter(syms);hist_set=set(hist_ids)
    eligible=[(entrez_id,symbol) for i,(entrez_id,symbol) in enumerate(zip(hist_ids,syms)) if entrez_id in assay_ids and entrez_id not in author_full and coverage[i]*20>=19*len(per_patient) and symbol_counts[symbol]==1]
    pilots=[v for v in author_full if v in assay_ids&hist_set];p_set=set(pilots);demo=[row['feature'] for row in csv.DictReader((auth/'PC9SKMELCOLO_L200_CERES_Features.csv').open())];
    with np.load(a/'history.npz') as z:
        assert z['pilot'].tolist()==pilots;assert z['targets'].tolist()==[v[0] for v in eligible];assert z['patients'].tolist()==sorted(per_patient)
        target_values=z['train_y'];historic_pilot=z['train_pilot']
        positions={gene:i for i,gene in enumerate(hist_ids)};targets_idx=[positions[gene] for gene,_ in eligible];pilot_idx=[positions[gene] for gene in pilots]
        for i,patient in enumerate(z['patients']):
            values=np.array(numbers[patient],dtype='f8');count=np.isfinite(values).sum(0)
            mean=np.divide(np.nansum(values,axis=0),count,out=np.full(len(names),np.nan),where=count>0).astype('f4')
            np.testing.assert_array_equal(mean[targets_idx],target_values[i]);np.testing.assert_array_equal(mean[pilot_idx],historic_pilot[i])
    zpath=auth/'ceres-infer.zip';zpath=zpath if zpath.is_file() else auth/'directory-only.partial';common=[];inclusive=[];axes=[];widths=Counter()
    with zipfile.ZipFile(zpath) as arch:
        paths=set(arch.namelist())
        for gene,symbol in eligible:
            folder='ceres-infer/L200_models/'
            path=folder+'feats_'+symbol+'.csv'
            if path not in paths or folder+'model_rd10_'+symbol+'.pkl' not in paths:continue
            rows=list(csv.DictReader(io.StringIO(arch.read(path).decode())))[:10]
            names_needed={row['feature'] for row in rows}
            ordered=[entrez(label) for label in demo if label in names_needed]
            if not (1<=len(ordered)<=10 and len(ordered)==len(names_needed) and set(ordered)<=p_set):continue
            inc=[pilots.index(gene_id) for gene_id in ordered]
            inclusive.append(gene);axes.append(inc+[-1]*(10-len(inc)));widths[len(inc)]+=1
            if len(inc)==10:common.append(gene)
    with np.load(a/'project.npz') as z:np.testing.assert_array_equal(z['genes'],common)
    with np.load(a/'project_all.npz') as z:
        np.testing.assert_array_equal(z['genes'],inclusive)
        np.testing.assert_array_equal(z['features'],axes)
    with np.load(a/'inputs.npz') as z,np.load(a/'history.npz') as history:
        roster=list(csv.DictReader((a/'roster.csv').open()))
        screens=z['ids'];actual_n=len(screens);true_counts=z['measured_pilot'].sum(1)
        np.testing.assert_array_equal(screens,[r['ScreenID'] for r in roster])
        np.testing.assert_array_equal(z['patients'],[r['PatientID'] for r in roster])
        raw,measured=official_matrix(auth/'pilot-responses',screens,pilots)
        np.testing.assert_array_equal(measured,z['measured_pilot'])
        restored=np.where(measured,raw,np.nanmedian(history['train_pilot'],axis=0)).astype('f4')
        np.testing.assert_array_equal(restored,z['test_pilot'])
        assert np.all(true_counts>=.9*len(pilots))
    return dict(historical_rows=len(found),historical_donors=len(per_patient),historical_genes=len(names),current_features=len(assay_ids),
                authors_landmarks=len(author_full),shared_pilot=len(pilots),absent_pilot=sorted(set(author_full)-p_set),historical_eligible=len(eligible),
                authors_common_targets=len(common),all_supported_targets=len(inclusive),historical_target_cells_rebuilt=len(per_patient)*len(eligible),
                historical_pilot_cells_rebuilt=len(per_patient)*len(pilots),feature_widths=dict(sorted(widths.items())),
                targets_include_any_pilot=bool(set(inclusive)&set(author_full)),
                shared_target_axis_sha256=hashlib.sha256(('\n'.join(common)+'\n').encode()).hexdigest(),held_n=actual_n,
                pilot_observations_per_donor=[int(true_counts.min()),int(true_counts.max())],historical_effect_file_sha256=archive_hash(old_file))


def audit(root,out):
    donor,lines,patient=screen_roster(root);target=target_roster(root,lines,patient)
    out.write_text(json.dumps(dict(metadata=donor,targets=target),indent=2,allow_nan=False)+'\n');print({k:v for k,v in target.items() if isinstance(v,int)},len(donor['alias_collisions']))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('out',type=Path);opt=p.parse_args();audit(opt.root,opt.out)
