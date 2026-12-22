"""Authorized static audit only; no native engine, rate or sequence evaluation."""
import hashlib,json,os,resource,shutil,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from vhcell.expression_registry import build_registry

XML='data/sparced/jupyter_notebooks/SPARCEDo4a_v1.xml'
XML_SHA='b06c0bf5b36af735607a6841de0bd7cfd7a9767380d0d6fed31f33aa2ef8ef6c'
TABLES={
 'OmicsData.txt':'0b8fa7294b9bf6d8793d18457cf6696124e4f0f4c18c69107effe7018c48ff3d',
 'Species.txt':'7761c0ba305960908dbf7ff768c95750d177b8de49e915f1ef644af73b9914e8',
 'Ratelaws.txt':'51f2ae48efe4b809946fdc3fe6b687b20971869edfb792b671442319c9697adf',
 'GeneReg.txt':'62730542e8bc34247b643da4a69ed627fdd9202e5a4e17fd49845d9e0f4c05ed',
 'Compartments.txt':'f4c0bb5931020ffcf6e7a463cec38258301778a74705755d18a39fa265a82ad8',
 'Initializer.txt':'4e7266c83ff6d122df583e5134f30135e9e0d3e0a06d36f068d8983d9266e117',
 'StoicMat.txt':'c6aba9917846548573fb095357ba9ecc4efd5045d4ebd30ff0056c0309978e67'}
POLICY='results/resource_budget_phase_v33.json'
POLICY_SHA='db406dd308f3e4a2c8f47ffd10ccc9f086e8dccc5c4da9793adb9d408fd752dd'
FILES=['src/vhcell/expression_registry.py','tests/test_expression_registry.py',
 'scripts/audit_expression_registry_v1.py','docs/EXPRESSION_BIRTH_REGISTRY.md',
 'results/expression_birth_registry_v1.json']


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(262144),b''):h.update(block)
    return h.hexdigest()


def guard():
    assert sha(ROOT/POLICY)==POLICY_SHA
    policy=json.loads((ROOT/POLICY).read_text());cap=32768
    assert policy['open_phases']['expression_birth_registry_v1']['maximum_complete_project_bytes']==cap
    current=sum((ROOT/name).stat().st_size for name in FILES if (ROOT/name).is_file())
    future=cap-current+policy['reserved_future_output_bytes']+sum(v['remaining_bytes']for k,v in policy['open_phases'].items()if k!='expression_birth_registry_v1')
    project=sum(p.stat().st_size for p in ROOT.rglob('*')if p.is_file())
    memory=next(int(x.split()[1])*1024 for x in Path('/proc/meminfo').read_text().splitlines()if x.startswith('MemAvailable:'))
    assert current<=cap and project+future<1024**3
    assert shutil.disk_usage(ROOT).free-future-8388608-policy['closed_Ram_private_unused_bytes_still_conservatively_reserved']>=1024**3
    assert memory>=6*1024**3
    return current


def main(forecast=False):
    resource.setrlimit(resource.RLIMIT_CORE,(0,0));os.sched_setaffinity(0,{0})
    output=ROOT/FILES[-1];assert not output.exists() and not output.is_symlink()
    pins={XML:XML_SHA,**{'data/sparced/input_files/'+name:h for name,h in TABLES.items()}}
    for name,h in pins.items():assert sha(ROOT/name)==h,name
    guard()
    table=ROOT/'data/sparced/input_files'
    registry=build_registry((ROOT/XML).read_bytes(),(table/'OmicsData.txt').read_text(),(table/'Species.txt').read_text())
    c=registry['counts']
    assert [c[k] for k in ['transcription','translation','unique_protein_stocks','shared_protein_stocks','shared_stock_writers']]==[141,137,102,23,58]
    assert c['TL_extent_destination_mismatches']==25 and c['RNA_compartment_overrides']==22
    assert registry['missing_translation_indices']==[27,28,29,30]
    registry.update(schema='expression_birth_registry_v1',passed_static_registry=True,
      source_sha256=pins,resource_sha256=POLICY_SHA,
      software_sha256={name:sha(ROOT/name)for name in FILES[:-1]},
      canonical_law_encoding='ElementTree C14N2; rewrite_prefixes=True,strip_text=True. SHA256 over ascending reactionID+NUL+canonical-byte-length+NUL+canonical MathML bytes per family. No algebraic simplification/evaluation.',
      scope='Source-declared births only; no counter integration, quantity repair, isoform/sequence assignment, physical yield, currency cost, resource admission or feedback. Ratelaws/GeneReg/StoicMat/Initializer are byte-pinned context, not re-executed. StoicMat SHA is a retained-file observation; the other table identities also match the prior quantity audit.')
    body=(json.dumps(registry,separators=(',',':'),allow_nan=False)+'\n').encode()
    before=guard()
    print(json.dumps({'forecast_complete_bytes':before+len(body),'result_bytes':len(body)}),flush=True)
    assert before+len(body)<=32768
    for name,h in pins.items():assert sha(ROOT/name)==h
    if forecast:return
    with output.open('xb') as stream:stream.write(body)
    total=guard()
    print(json.dumps({'passed_static_registry':True,'result_sha256':sha(output),'result_bytes':len(body),
                     'complete_phase_bytes':total,'source_rate_or_native_calls':0}))


if __name__=='__main__':main('--forecast' in sys.argv[1:])
