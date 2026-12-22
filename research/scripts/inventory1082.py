"""Reconcile sources by sample overlap. Never acquire observations from a catalog search."""
from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import json
import sys
import re
from scripts.acquire1079 import auxiliary, inventory


def families(records):
    """Take the transitive closure of study links through either type of sample."""
    ids=defaultdict(set)
    mapping={}
    for d in records:
        series=d['geo_id']
        mapping[series]=series
        for key in d['ctrl_ids']+d['pert_ids']:
            ids[key].add(series)
    links=[v for v in ids.values() if len(v)>1]
    for series in links:
        components={mapping[k] for k in series}
        for key in mapping:
            if mapping[key] in components:
                mapping[key]=min(components)
    return mapping,len(links)


def read(path):
    return json.loads(path.read_bytes())


def run(root):
    folder=root/'acquisition'
    meta=root/'catalog'
    source=[d for d in read(folder/'single_drug_perturbations-v1.0.json') if d['organism']=='human']
    components,shared=families(source)
    studies=[]
    prior=set((meta/'prior_ids.txt').read_text().split())
    for key in sorted(components):
        rows=[d for d in source if d['geo_id']==key]
        studies.append(dict(series=key,component=components[key],signatures=len(rows),
                            samples=len({i for d in rows for i in d['ctrl_ids']+d['pert_ids']}),
                            prior_reference=key in prior))
    raw=read(meta/'mw.json')
    if not raw:
        raise ValueError('Missing Workbench inventory')
    humans=[v for v in raw.values() if 'sapiens' in (v['species'] or '').lower()]
    tracers=[r['study_id'] for r in humans if re.search('isotop|[1¹][3³]c|trac(er|ing)|infusion',
                                                    r['study_title'],re.I)]
    atlas=read(meta/'sc_catalog')
    geo=[]
    for f in sorted(meta.glob('geo_[0-9]*.json')):
        rows=read(f)['result']
        geo.extend(rows[i]['accession'] for i in rows['uids'])
    bio={v['accession'] for f in meta.glob('bia*.json') for v in read(f)['hits']}
    counts=dict(geo_series=len(set(geo)),geo_no_prior_id=len(set(geo)-prior),
                geo_shortlist=len(read(meta/'shortlist.json')),bioimage_studies=len(bio),
                mw_total=len(raw),mw_human=len(humans),mw_title_tracer=len(tracers),
                mw_studies_inspected=len(list(meta.glob('ST*_analysis.json'))),
                mw_dictionaries=len(list(meta.glob('AN*_fields.json'))),
                cellxgene_human=sum(any(any(v['label']=='Homo sapiens' for v in d['organism'])
                                             for d in c['datasets']) for c in atlas))
    receipts=[]
    for path in sorted(folder.glob('*.json')):
        if path.name.endswith('v1.0.json'):
            continue
        row=read(path)
        key=row['key']
        if key.endswith('.h5ad') and not auxiliary(key):
            raise ValueError('Unexpected assay outside allowlist')
        assert (folder/key).stat().st_size==row['size']
        receipts.append(row)
    allowed={t[0] for group in ['paired','additional'] for t in inventory(root,group)}
    acquired={row['key'] for row in receipts if row['key'].endswith('.h5ad')}
    catalogs={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(meta.iterdir())
              if f.is_file() and (f.suffix in ['.json','.txt'] or f.name in ['scperturb','sc_catalog','tahoe_tree','tahoe_meta'])}
    summary=dict(signatures=len(source),series=len(studies),sample_connected_groups=len(set(components.values())),
                 shared_gsm=shared,unique_gsm=len({i for d in source for i in d['ctrl_ids']+d['pert_ids']}),
                 unique_comparisons=len({(d['geo_id'],tuple(sorted(d['ctrl_ids'])),tuple(sorted(d['pert_ids']))) for d in source}),
                 archive_bytes=sum(row['size'] for row in receipts),scperturb_files=len(acquired),
                 scperturb_by_team=dict(Counter(row['program'] for row in receipts if row['key'] in acquired)))
    print(json.dumps(dict(summary=summary,metadata_only_counts=counts,creeds=studies,receipts=receipts,
                          allowed_scp_not_acquired=sorted(allowed-acquired),catalog_hashes=catalogs),indent=2))


if __name__=='__main__':
    run(Path(sys.argv[1]))
