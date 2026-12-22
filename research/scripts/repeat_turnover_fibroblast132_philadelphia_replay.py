"""Cross-check the archival Skyline document against the depositor's Panorama precursor table."""
import gzip
import io
import json
from pathlib import Path
import sys
import time

import numpy as np
import requests
from repeat_p21_probability109_issue import checked,stream_packet
from repeat_p21_probability_review import remote
from repeat_turnover_24h_transfer129_release import verify
from repeat_turnover_external_data import digest
from repeat_turnover_fibroblast132 import library_mapping
from repeat_turnover_sparse_source import save_json

ENDPOINT='https://panoramaweb.org/Panorama%20Public/2020/U%20of%20Pennsylvania%20Garcia%20Lab%20-%20SILAC-DIA/query-selectRows.api'
FIELDS=['Id','SampleFileId','PrecursorId/PeptideId/Sequence','PrecursorId/PeptideId/PeptideModifiedSequence','PrecursorId/PeptideId/Decoy',
        'PrecursorId/Charge','PrecursorId/IsotopeLabelId/Name','TotalAreaFragment']


def projected_rows(response):
    """Keep the requested physical measurements when LabKey appends display links."""
    measurements=[]
    for row in response['rows']:
        missing=set(FIELDS).difference(row)
        if missing:
            raise ValueError(f'Missing native precursor fields: {sorted(missing)}')
        measurements.append({field:row[field] for field in FIELDS})
    return measurements


def get_page(sample,offset):
    params=dict(schemaName='targetedms',queryName='PrecursorChromInfo',maxRows=10000,offset=offset,
                **{'query.columns':','.join(FIELDS),'query.SampleFileId~eq':str(sample),'query.sort':'Id'})
    for attempt in range(7):
        response=requests.get(ENDPOINT,params=params,timeout=100)
        if response.status_code not in (429,500,502,503,504):response.raise_for_status();return response.json()
        delay=response.headers.get('Retry-After','')
        time.sleep(int(delay) if delay.isdigit() else min(60,4*2**attempt))
    response.raise_for_status()


def run(root,backup):
    out=root/'independent_replay';out.mkdir(exist_ok=True)
    while not (root/'issue_restore.json').exists():time.sleep(5)
    issue=verify(root,backup,'issue')
    cohort=json.loads((root/'cohorts.json').read_text())['philadelphia']
    sample=json.loads((out/'matched_sample_metadata.json').read_text())['rows']
    if len(sample)!=1 or sample[0]['ReplicateId/Name']!=cohort or sample[0]['ReplicateId/RunId']!=97384:raise ValueError('Different receiving harvest')
    sample=sample[0]['Id'];all_ids=set();offset=0;rows=[]
    while True:
        file=out/f'precursor_rows_{offset:06}.json.gz'
        if file.exists():
            with gzip.open(file,'rt') as h:page=json.load(h)
        else:
            response=get_page(sample,offset)
            page=dict(rows=projected_rows(response),total=response['rowCount'],sample=sample,offset=offset,source=ENDPOINT,columns=FIELDS)
            with gzip.open(file.with_suffix('.receiving'),'wt') as h:json.dump(page,h)
            file.with_suffix('.receiving').replace(file)
        if page['offset']!=offset or page['sample']!=sample or page['columns']!=FIELDS:raise ValueError('Different sample or extraction offset')
        for r in page['rows']:
            if r['SampleFileId']!=sample or r['Id'] in all_ids:raise ValueError('Duplicated or different native precursor result')
            all_ids.add(r['Id']);rows.append([r[f] for f in FIELDS[2:]])
        offset+=len(page['rows'])
        if offset==page['total']:break
        if not page['rows'] or offset>page['total']:raise ValueError('Incomplete native precursor table')
    with np.load(root/'forecasts.npz') as predictions:ids=predictions['ids']
    aliases=json.loads((root.parent/'2026-12-08-repeat-protein-16h-transfer/gene_identifiers.json').read_text())['accessions']
    library=root/'opaque/philadelphia.elib';checked(library,json.loads(library.with_name(library.name+'.json').read_text())['sha256'])
    mapping=library_mapping(library,aliases);wanted=set(ids)
    unique={s:next(iter(g)) for s,g in mapping.items() if len(g)==1 and (g&wanted)}
    adapter=root.parent/'2026-12-07-repeat-tabdpt-gpu/post_reboot/transport/remote_capacity.py'
    source="""
import sys,json,io
from collections import defaultdict
from statistics import median
import numpy as np
with np.load(io.BytesIO(sys.stdin.buffer.read())) as packet:
 ids=packet['ids'];records=json.loads(packet['rows'].item());unique=json.loads(packet['mapping'].item())
peaks=defaultdict(dict)
for sequence,modified,decoy,charge,channel,value in records:
 if decoy or sequence not in unique or channel not in ['light','heavy'] or value is None:continue
 key=(sequence,modified or sequence,int(charge))
 if channel in peaks[key] and peaks[key][channel]!=value:raise ValueError('Inconsistent native charge values')
 peaks[key][channel]=value
mods=defaultdict(list)
for (s,m,c),isotopes in peaks.items():
 l=isotopes.get('light',0);h=isotopes.get('heavy',0)
 if l>0 and h>0:mods[s,m].append(float(l)/(l+h))
backbones=defaultdict(list)
for (s,m),fractions in mods.items():backbones[s].append(median(fractions))
genes=defaultdict(list)
for s,fractions in backbones.items():genes[unique[s]].append(median(fractions))
vector=[median(genes[g]) if g in genes else float('nan') for g in ids]
buffer=io.BytesIO();np.savez_compressed(buffer,ids=ids,measured=np.array(vector),paired=len(backbones),physical_rows=len(records));sys.stdout.buffer.write(buffer.getvalue())
"""
    target=out/'philadelphia_panorama.npz'
    if not target.exists():target.write_bytes(remote(adapter,source,'panorama',stream_packet(ids=ids,rows=json.dumps(rows),mapping=json.dumps(unique))))
    while not (root/'outcomes/philadelphia.json').exists():time.sleep(5)
    primary=root/'outcomes/philadelphia.npz'
    with np.load(primary) as a,np.load(target) as b:
        np.testing.assert_equal(a['ids'],b['ids']);old=a['measured'][:,0];new=b['measured'];common=np.isfinite(old)&np.isfinite(new);delta=np.abs(old[common]-new[common])
        evidence=dict(primary_observed=int(np.isfinite(old).sum()),archive_observed=int(np.isfinite(new).sum()),common=int(common.sum()),native_database_rows=len(rows),
             paired_backbones=int(b['paired']),only_primary=int((np.isfinite(old)&~common).sum()),only_archive=int((np.isfinite(new)&~common).sum()),
             maximum=float(delta.max()) if len(delta) else None,median=float(np.median(delta)) if len(delta) else None,
             exact=int((delta==0).sum()),within_one_ppm=int((delta<=1e-6).sum()))
    save_json(out/'philadelphia_audit.json',dict(issue=issue['release'],primary=digest(primary),archive=digest(target),sample=sample,cohort=cohort,
              pages={q.name:digest(q) for q in out.glob('precursor_rows_*.json.gz')},evidence=evidence))


if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
