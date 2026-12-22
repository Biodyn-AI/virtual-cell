"""Study 834. Re-enroll complete index sets without opening any assay file."""
from copy import deepcopy
from hashlib import sha256
import json
import re
import sys
from urllib.parse import urlencode
from xml.etree import ElementTree

from scripts import systems_polysome_stress as first
from scripts.systems_redistribution_design import checked, manifest, REPO, require


ROOT = first.ROOT.with_name('2026-12-19-systems-polysome-complete')
PLAN = '2a13ebbf0bff6a41343e57a3f27a1a4f566c46a7323ae1a11eb5d1eee95f53ef'
PREVIOUS = 'c55279c95a09aeee28d3e16323d7f0179568e23fa56311729770d4dc7b587c30'
DESIGN = 'a66f6134034ee8435c9fdffa7b54008d09c50cabb17007a3091cb22cde246d92'
LOCK = '5a7ea14bed5e2fa037916c20697f088a873998bbb79cced721897e4774ed6207'
API = 'https://eutils.ncbi.nlm.nih.gov/entrez/eutils/'
POSITIONS = {'NCI':(1,13,7,19),'Indiana':(1,7,10,16)}


def collect():
    """Only sample identities and submitted file names are retained from SRA XML."""
    query = API+'esearch.fcgi?'+urlencode(dict(db='sra',retmode='json',term='PRJNA1145281',retmax=60))
    search,body = first.metadata(query)
    ids = json.loads(body)['esearchresult']['idlist']
    require(len(ids)==len(set(ids))==30,'Incomplete sequencing inventory')
    url = API+'efetch.fcgi?'+urlencode(dict(db='sra',id=','.join(ids),retmode='xml'))
    evidence,body = first.metadata(url)
    rows = []
    for group in ElementTree.fromstring(body):
        require(group.findtext("./STUDY/IDENTIFIERS/EXTERNAL_ID[@namespace='BioProject']")=='PRJNA1145281'
                and group.find('STUDY').get('alias')=='GSE274146','Wrong source')
        [run] = group.findall('./RUN_SET/RUN')
        gsm = group.find('SAMPLE').get('alias')
        exp = group.find('EXPERIMENT')
        require(exp.get('alias')==run.get('alias')==gsm+'_r1','Conflicting sample identities')
        files = [node.get('filename') for node in run.findall('./SRAFiles/SRAFile') if node.get('semantic_name')=='fastq']
        rows.append(dict(gsm=gsm,run=run.get('accession'),experiment=exp.get('accession'),files=files,
                         biosample=group.findtext("./SAMPLE/IDENTIFIERS/EXTERNAL_ID[@namespace='BioSample']")))
    print(first.write(ROOT/'metadata/aliases.json',dict(search=search,source=evidence,records=rows)))


def aliases(rows,samples):
    codes = {}
    for row in rows:
        key = row['gsm']
        require(key in samples and key not in codes and
                all(samples[key][k]==row[k] for k in ('run','experiment','biosample')),'Wrong library identity')
        matches = [re.fullmatch(r'(D056T[0-9]+)\.R([12])\.fastq\.gz',k,re.I) for k in row['files']]
        require(len(matches)==2 and all(matches) and {m[2] for m in matches}=={'1','2'}
                and matches[0][1].upper()==matches[1][1].upper(),'Ambiguous original read names')
        codes[key] = matches[0][1].upper()
    require(set(codes)==set(samples) and len(set(codes.values()))==len(codes),'Incomplete filename bijection')
    return codes


def enroll(site,file,rows=()):
    entry = deepcopy(file)
    labels = entry['header']
    samples = entry['samples']
    require(set(samples)==set(first.design(site)) and entry['eligible']==(site=='Indiana')
            and labels[0]==('geneID' if site=='Curie' else 'GeneID')
            and len(labels)==len(set(labels)),'Unexpected original header or decision')
    names = aliases(rows,samples) if site=='Curie' else {k:k for k in samples}
    missing = ['GSM2480997'] if site=='NCI' else []
    require(set(labels[1:])==set(names.values())-set(missing),'Changed sample coverage')
    columns = {k:labels.index(v) for k,v in names.items() if k not in missing}
    indices = list(range(2 if site=='NCI' else 1,entry['replicates']+1))
    by_slot = {}
    for gsm,(slot,_,_) in first.design(site).items():
        sample = samples[gsm]
        require(sample['group']==(list(slot) if slot else None),'Changed sample group')
        if slot and slot[2] in indices:
            by_slot[slot] = columns[gsm]
        else:
            sample['group'] = None
    selected = {arm:{fraction:[by_slot[arm,fraction,k] for k in indices] for fraction in ('input','poly')}
                for arm in ('control','treated')}
    groups = [v for arm in selected.values() for v in arm.values()]
    if site in POSITIONS:
        require(groups==[list(range(j,j+len(indices))) for j in POSITIONS[site]],'Different selected positions')
    used = set(by_slot.values())
    excluded = sorted(set(columns.values())-used)
    require(len(used)==4*len(indices) and len(excluded)=={'NCI':3,'Indiana':6,'Curie':18}[site]
            and used|set(excluded)==set(range(1,len(labels))),'Incomplete column partition')
    entry.pop('reason',None)
    return dict(entry,eligible=True,replicates=len(indices),indices=indices,selected=selected,
                annotation=[0],excluded=excluded,missing=missing,columns=columns)


def issue(pin):
    for name,digest in manifest(ROOT/'frozen.sha256',pin).items():
        checked(ROOT/name,digest)
    for name,digest in json.loads((ROOT/'program.json').read_text()).items():
        checked(REPO/name,digest)
    checked(ROOT/'plan.md',PLAN)
    checked(REPO/'docs/repeat_systems_polysome_complete_plan.md',PLAN)
    for name,digest in manifest(first.ROOT/'SHA256SUMS',PREVIOUS).items():
        checked(first.ROOT/name,digest)
    prior = first.issue(LOCK)
    original = checked(first.ROOT/'issued/issued.json',DESIGN)
    require((json.dumps(prior,sort_keys=True,indent=2,ensure_ascii=False)+'\n').encode()==original
            and not prior['primary_pair'],'Original review changed')
    sources = json.loads(original)['files']
    files = {k:enroll(k,sources[k]) for k in POSITIONS}
    try:
        records = json.loads((ROOT/'metadata/aliases.json').read_text())['records']
        files['Curie'] = enroll('Curie',sources['Curie'],records)
    except ValueError as exc:
        files['Curie'] = dict(sources['Curie'],eligible=False,reason=str(exc))
    return dict(study=834,lock=pin,plan=PLAN,previous=DESIGN,primary_pair=True,files=files)


if __name__=='__main__':
    mode = sys.argv[1]
    if mode=='metadata':
        collect()
    elif mode=='issue':
        print(first.write(ROOT/'issued/issued.json',issue(sys.argv[2])))
    elif mode=='replay':
        require(issue(sys.argv[2])==json.loads(checked(ROOT/'issued/issued.json',sys.argv[3])),'Replay mismatch')
    else:
        raise ValueError('Unknown mode')
