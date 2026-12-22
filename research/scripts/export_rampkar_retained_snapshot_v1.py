"""Publish every retained JSON field, preserving the original final failure."""
import json,unittest
import hashlib,os,resource,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
SELF='scripts/export_rampkar_retained_snapshot_v1.py'
REVIEWER='code_history/review_rampkar_retained_export_saved_v1.py'
RECIPE='models/rampkar_retained_export_v1.json'
OUTPUT='results/rampkar_retained_export_v1.json'
PEER='results/rampkar_retained_export_prelaunch_review_v1.json'
PARENT='results/rampkar_window_headers_v1.json'
FIXED={'results/resource_budget_phase_v91.json':'cfff180c96673eaa30e667bb4a8cb209856d6d0ff10a5df21010daefc5237aef',
 'models/rampkar_window_headers_v1.json':'c1ecaa4f6705d01a51d1f2456250d200093a7b526099ba4bb7157ef2e669a3be',
 PARENT:'b6c0096be1a05b9a102531ec8bfaf841ead90f0a64a9231cb3599ffecb7d3955',
 'results/rampkar_window_headers_saved_review_v1.json':'a4b0fb19eb84039dc09c891bfbbb694b900af21531420f96beab1183de0efaa4',
 'results/rampkar_window_headers_preservation_v1.json':'edb0022db962c991768b7b88b3e11258b819bd55015c29006506078482d05135'}
INPUTS=[*FIXED,SELF,REVIEWER]
FILES=[SELF,REVIEWER,'models/rampkar_retained_export_draft_v1.json',RECIPE,PEER,OUTPUT,
       'results/rampkar_retained_export_saved_review_v1.json','results/rampkar_retained_export_preservation_v1.json']
LIMITS={'CPU_seconds':20,'whole_wall_seconds':30,'RSS_bytes':268435456,
 'prelaunch_MemAvailable_bytes':7516192768,'live_MemAvailable_bytes':6442450944,'CPU_affinity':[0],'core_limit':0}
CACHE=Path('/home/ubuntu/.cache/vhcell-rampkar-window-headers-v1')
SNAPSHOT_SHA='2d2a0ae0a12b204aa7d1c9b35d1e94c553126cc968d4d721bffa5d201648ce45'
def require(ok):
    if not ok: raise ValueError('EXPORT_BINDING')
def encoded(v): return (json.dumps(v,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_bytes())
def snapshot_object(raw,expected_sha):
    require(hashlib.sha256(raw).hexdigest()==expected_sha)
    value=json.loads(raw); require(encoded(value)==raw); return value
def recipe_contract():
    return {'schema':'rampkar_retained_export_recipe_v1','maximum_code_bytes':131072,'maximum_result_bytes':98304,
      'snapshot_bytes':62347,'snapshot_sha256':SNAPSHOT_SHA,'cache':str(CACHE),'new_private_bytes':0,'export_only':True,
      'phase_files':FILES,'limits':LIMITS,'global_project_free_guards_owned_by_root':True}
def verify(pins):
    for n,h in pins.items(): require((ROOT/n).is_file() and not (ROOT/n).is_symlink() and digest(ROOT/n)==h)
def verify_private(journal):
    st=CACHE.lstat(); require(CACHE.is_dir() and not CACHE.is_symlink() and CACHE.resolve()==CACHE and st.st_uid==os.getuid() and st.st_mode&0o777==0o700)
    require(journal['path']==str(CACHE) and {p.name for p in CACHE.iterdir()}==set(journal['files'])=={'window_stats.xlsx','exploration.json','inventory.json'})
    for n,v in journal['files'].items():
        p=CACHE/n; st=p.lstat()
        require(p.is_file() and not p.is_symlink() and st.st_nlink==1 and st.st_uid==os.getuid()
             and st.st_mode&0o777==0o600 and st.st_size==v['bytes'] and digest(p)==v['sha256'])
def check_limits(pre=False):
    mem=next(int(s.split()[1])*1024 for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:'))
    u=resource.getrusage(resource.RUSAGE_SELF)
    require(mem>=LIMITS['prelaunch_MemAvailable_bytes' if pre else 'live_MemAvailable_bytes']
      and u.ru_maxrss*1024<=LIMITS['RSS_bytes'] and u.ru_utime+u.ru_stime<LIMITS['CPU_seconds'])
def main(sha):
    start=time.monotonic(); os.umask(0o077); os.sched_setaffinity(0,{0})
    resource.setrlimit(resource.RLIMIT_CORE,(0,0)); resource.setrlimit(resource.RLIMIT_CPU,(20,20))
    require(digest(ROOT/RECIPE)==sha); plan=read(ROOT/RECIPE)
    require(all(plan.get(k)==v for k,v in recipe_contract().items()) and plan['status']=='FROZEN'
         and set(plan['input_sha256'])==set(INPUTS) and set(plan['approval_sha256'])=={PEER}
         and all(plan['input_sha256'][k]==v for k,v in FIXED.items()))
    pins={**plan['input_sha256'],**plan['approval_sha256'],RECIPE:sha}; verify(pins)
    require(read(ROOT/PEER)['passed'] is True and (ROOT/SELF).stat().st_size<=8192
      and not (ROOT/OUTPUT).exists() and not (ROOT/OUTPUT).is_symlink()); check_limits(True)
    parent=read(ROOT/PARENT); require(parent['passed'] is False and parent['failure']['code']=='RESULT_CAP')
    journal=parent['private_journal']; verify_private(journal)
    raw=(CACHE/'exploration.json').read_bytes(); require(len(raw)==62347 and hashlib.sha256(raw).hexdigest()==SNAPSHOT_SHA)
    obj=snapshot_object(raw,SNAPSHOT_SHA)
    require(parent['exploration_file']=={'bytes':62347,'sha256':SNAPSHOT_SHA}
      and obj['protocol_sha256']==parent['protocol_sha256'])
    result={'schema':'rampkar_retained_export_result_v1','passed':True,'recipe_sha256':sha,'original_final_passed':False,
      'original_final_reason':'RESULT_CAP','snapshot_precedes_final_publication':True,'export_only':True,
      'biological_adoption':False,'numeric_cell_values_cast':False,'new_HTTP_XML_calls':0,
      'original_private_snapshot_sha256':SNAPSHOT_SHA,'complete_retained_snapshot':obj,
      'all_parent_pins_unchanged':True,'all_private_bytes_modes_unchanged':True}
    verify_private(journal); verify(pins); check_limits(); out=encoded(result); require(len(out)<=98304 and time.monotonic()-start<30)
    fd=os.open(ROOT/OUTPUT,os.O_WRONLY|os.O_CREAT|os.O_EXCL|getattr(os,'O_NOFOLLOW',0),0o600)
    with os.fdopen(fd,'wb') as f: require(f.write(out)==len(out))

class Manufactured(unittest.TestCase):
    def test_all_keys_and_inner_success_are_preserved(self):
        value={'passed':True,'preview':{'value':'001.20'},'other':[1,None]}
        raw=encoded(value)
        self.assertEqual(snapshot_object(raw,hashlib.sha256(raw).hexdigest()),value)
    def test_noncanonical_or_removed_key_is_not_the_same_snapshot(self):
        raw=b'{ "a":1}\n'
        with self.assertRaises(ValueError): snapshot_object(raw,hashlib.sha256(raw).hexdigest())
        original=encoded({'a':1,'b':2})
        with self.assertRaises(ValueError): snapshot_object(encoded({'a':1}),hashlib.sha256(original).hexdigest())

if __name__=='__main__':
    if sys.argv[1:]==['--self-test']: unittest.main(argv=[sys.argv[0]])
    else: require(len(sys.argv)==2); main(sys.argv[1])

