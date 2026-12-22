"""Preserve opaque deposited survey/PSM files without opening isotope measurements."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import json,re,requests,sys,time
root=Path(sys.argv[1]).resolve()
meta=root.parent/'2026-12-07-repeat-turnover-prospects/historic_source_qualification/colorado_splat'
items=[]
for accession in ('JPST001919','JPST002379'):
 registry=json.loads((meta/(accession+'_proxi.json')).read_text())
 for f in registry['datasetFiles']:
  name=f['value'].split('/')[-1]
  m=re.fullmatch(r'(20220725_JC_SILAC_LOPIT_CTRL|20220805_JC_SILAC_LOPIT_CTRL_BioRep2|20231012_JCSPLAT_CTRL_BR3)_[Ff](\d+)\.(pep.xml|mzML.gz|mzML)',name)
  if m:items.append(dict(project=accession,culture=m[1],fraction=int(m[2]),kind=m[3],name=name,url='https://storage.jpostdb.org/'+accession+'/'+name))
if len(items)!=120 or len({(i['culture'],i['fraction']) for i in items})!=60:raise ValueError('Different native control MS1/PSM pairs')
def head(x):
 for retry in range(5):
  try:
   rr=requests.head(x['url'],timeout=(8,30));rr.raise_for_status()
   return dict(**x,bytes=int(rr.headers['Content-Length']),etag=rr.headers['ETag'])
  except requests.RequestException:
   if retry==4:raise
   time.sleep(retry+1)
def checksum(p):
 with p.open('rb') as f:
  h=sha256()
  while block:=f.read(1024**2):h.update(block)
  return h.hexdigest()
def get(item):
 folder=root/'physical'/item['culture'];folder.mkdir(exist_ok=True,parents=True)
 dest=folder/item['name'];side=dest.with_name(dest.name+'.sha256')
 if side.is_file():
  if dest.stat().st_size!=item['bytes'] or side.read_text().strip()!=checksum(dest):raise ValueError('Stored source changed')
  return
 part=dest.with_suffix(dest.suffix+'.partial')
 for attempt in range(7):
  start=part.stat().st_size if part.exists() else 0
  if start==item['bytes']:break
  if start>item['bytes']:raise ValueError('Oversized source')
  try:
   with requests.get(item['url'],headers={'Range':f"bytes={start}-{item['bytes']-1}",'If-Match':item['etag']},stream=True,timeout=(12,50)) as rr:
    rr.raise_for_status()
    if rr.headers.get('etag')!=item['etag'] or not (rr.status_code==206 and rr.headers['Content-Range']==f"bytes {start}-{item['bytes']-1}/{item['bytes']}" or rr.status_code==200 and start==0):
     raise ValueError('Changed source identity or byte range')
    with part.open('ab') as out:
     for block in rr.iter_content(2**19):
      if block:out.write(block)
   if part.stat().st_size==item['bytes']:break
  except requests.RequestException:
   if attempt==6:raise
   time.sleep(2**min(attempt,4))
 if not part.exists() or part.stat().st_size!=item['bytes']:raise ValueError('Incomplete native source')
 part.replace(dest);side.write_text(checksum(dest)+'\n');print(item['culture'],item['name'],item['bytes'],flush=True)
reg=root/'colorado_receiving_registry.json'
if not reg.exists():
 with ThreadPoolExecutor(5) as pool:records=list(pool.map(head,items))
 reg.write_text(json.dumps(dict(files=records,quantities_decoded=0,samples=3),indent=2))
records=json.loads(reg.read_text())['files']
# First stage a paired survey/PSM from each culture for downstream instrument verification.
records.sort(key=lambda i:(i['fraction']!=1,i['fraction'],i['kind']!='pep.xml',i['culture']))
with ThreadPoolExecutor(3) as pool:
 for _ in pool.map(get,records):pass
