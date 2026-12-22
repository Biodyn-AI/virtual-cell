"""Check secondary-screen identity against historical aliases and the 19Q4 model registry."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import urllib.request

from pancrispr_second import STUDY, PRIMARY, FIELDS, outcome_rows
from pancrispr_independent import alias_key
from organoid_trplet import digest


def audit(root):
    s=root/'source-archives'; a=root/'analyses'; local=s/STUDY; old=s/'organoid-fitness-published'; latest=s/'2026-12-05-broad-organoid-cohort-metadata';src=s/PRIMARY
    p=local/'19q4_sample_info.csv';f=next(f for f in json.loads((src/'19q4_release.json').read_text())['files'] if f['name']=='sample_info.csv')
    if not p.exists():
        with urllib.request.urlopen(f['download_url'],timeout=30) as reply:b=reply.read()
        if len(b)!=f['size'] or hashlib.md5(b).hexdigest()!=f['computed_md5']:raise ValueError('Historical alias archive changed')
        p.write_bytes(b)
    if hashlib.md5(p.read_bytes()).hexdigest()!=f['computed_md5']:raise ValueError('Historical metadata checksum changed')
    history={}; exposed=set()
    for k,path in [('19q4',src/'19q4_Achilles_gene_effect.csv'),('23q2',old/'trplet/CRISPR_DepMap_23Q2_Score_Chronos.csv'),('24q4',old/'depmap24q4/CRISPRGeneEffect.csv')]:
        history[k]=outcome_rows(path);exposed.update(history[k])
    for path in [(a/PRIMARY/'roster.csv'),(a/'2026-12-05-organoid-adherent-transfer/roster.csv')]:
        with path.open() as stream:exposed.update(row['ModelID'] for row in csv.DictReader(stream))
    for name in ('manuscript_433_control_screens.json','manuscript_94_screens.json'):
        exposed.update(r['ModelID'] for r in json.loads((s/'2026-12-05-broad-nextgen-index'/name).read_text()))
    # Value-to-ID registry spans different names/identifiers across all four releases.
    values=defaultdict(set); patient_ids=defaultdict(set)
    def index(model,field,value):
        if field=='PatientID' and value:patient_ids[model].add(value);return
        key=alias_key(field,value)
        if key and (field in FIELDS or field=='COSMIC'):values[('name' if field in FIELDS[:3] else field,key)].add(model)
    for filename in (latest/'depmap_model_metadata.json',latest/'model_alias_metadata.json'):
        for field,column in json.loads(filename.read_text()).items():
            for model,value in column.items():index(model,field,value)
    for filename in (old/'depmap24q4/Model.csv',latest/'23q2-Model.csv'):
        with filename.open() as fh:
            for row in csv.DictReader(fh):
                for field in [*FIELDS,'PatientID']:index(row['ModelID'],field,row.get(field))
    with p.open() as fh:
        for row in csv.DictReader(fh):
            for field,column in [('StrippedCellLineName','stripped_cell_line_name'),('CCLEName','CCLE_Name'),('SangerModelID','Sanger_model_ID'),('RRID','RRID'),('COSMIC','COSMIC_ID')]:index(row['DepMap_ID'],field,row[column])
            for raw in re.split(r'[;/|,]',row['alias']):index(row['DepMap_ID'],'CellLineName',raw)
    prev={p for model in exposed for p in patient_ids[model]};exposed.update(model for model,patients in patient_ids.items() if patients & prev)
    with (a/STUDY/'roster.csv').open() as fh:roster=list(csv.DictReader(fh))
    held={row['ModelID'] for row in roster};hits=[]
    for (field,key),models in values.items():
        if models&held and models&exposed:hits.append(dict(field=field,value=key,models=sorted(models&held),exposed=sorted(models&exposed)))
    exposed_ids={period:sorted(set(data)&held) for period,data in history.items()}
    out=dict(registered=len(roster),excluded_collisions=hits,exact_model_matches=exposed_ids,aliased_patients=sorted({model for model in held if patient_ids[model]&prev}),
             source_19q4_meta_sha256=digest(p),modern_alias_sha256=digest(latest/'model_alias_metadata.json'),roster_sha256=digest(a/STUDY/'roster.csv'))
    (a/STUDY/'extended_alias_audit.json').write_text(json.dumps(out,indent=2)+'\n');print(hits,exposed_ids,out['aliased_patients'])


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('root',type=Path);audit(cli.parse_args().root)
