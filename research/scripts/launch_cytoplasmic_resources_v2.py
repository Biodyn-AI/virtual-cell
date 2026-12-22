"""Run one frozen eighty-owner resource admission with the existing owned-child watchdog."""
import argparse,importlib.util,json,os,resource,shutil,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
POLICY='results/resource_budget_phase_v42.json'
POLICY_SHA='14971cce66a789bde9fe16ca65eeaa33a7eb0ca7e0ac8a510c103834c5c6fac6'
PRIVATE=Path('/home/ubuntu/.cache/vhcell-cytoplasmic-resources-v2')
APPROVALS=('results/cytoplasmic_resources_root_review_v2.json','results/cytoplasmic_resources_prelaunch_review_v2.json')

def load(name):
 spec=importlib.util.spec_from_file_location(name,ROOT/'scripts'/f'{name}.py')
 m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def budget_forecast(policy,*,code,project,free,memory,private,prelaunch=False):
 cap=policy['open_phases']['cytoplasmic_resources_v2']['maximum_complete_project_bytes']
 other=sum(v['remaining_bytes'] for k,v in policy['open_phases'].items() if k!='cytoplasmic_resources_v2')
 future=cap-code+other+policy['reserved_future_output_bytes'];remaining_private=67108864-private
 if min(code,project,free,memory,private)<0 or code>cap or private>67108864:
  raise ValueError('Complete source phase or private-journal cap')
 if project+future>=policy['maximum_project_path_visible_bytes'] or free-future-remaining_private<policy['minimum_filesystem_free_bytes']:
  raise ValueError('Project cap or filesystem-free floor')
 if memory<(7 if prelaunch else 6)*1024**3:raise ValueError('Available-memory floor')
 return {'remaining_project_bytes':future,'remaining_private_bytes':remaining_private}

def owned_cpu_seconds(watchdog, process_root=Path('/proc'), *, ticks_per_second=None):
 """Count current and waited CPU once across the complete owned process tree.

 Waited descendants appear in their living parent's cutime/cstime; an exited
 child disappears from /proc when reaped. Fresh PID/starttime checks avoid
 charging a reused PID. Missing terminated rows are caught by the next parent
 aggregate sample; the maximum observed total is retained by the caller.
 """
 if ticks_per_second is None:ticks_per_second=os.sysconf('SC_CLK_TCK')
 records=[{'pid':os.getpid(),'starttime':None},*watchdog.owned_descendants()]
 total=0
 for entry in records:
  try:
   raw=(process_root/str(entry['pid'])/'stat').read_text()
   fields=raw[raw.rfind(') ')+2:].split()
   if entry['starttime'] is not None and int(fields[19])!=entry['starttime']:continue
   # Dead rows may linger in a snapshot after wait charged the parent.
   # Unreaped zombies (Z) still own their CPU and must remain counted.
   if fields[0] in ('X','x'):continue
   total+=sum(int(fields[index]) for index in (11,12,13,14))
  except (FileNotFoundError,ProcessLookupError):continue
 return total/ticks_per_second

def launch(protocol,expected):
 sys.path.insert(0,str(ROOT/'scripts'));worker=load('run_cytoplasmic_resources_v2');watch=load('supervise_lm_payloads')
 plan=json.loads(Path(protocol).read_text());worker.require_plan(plan);worker.authenticate(plan)
 if worker.digest(protocol)!=expected or worker.digest(ROOT/POLICY)!=POLICY_SHA:raise ValueError('Frozen protocol/policy pin')
 if set(plan['approval_sha256'])!=set(APPROVALS):raise ValueError('Root and peer approval required')
 def authenticate():
  worker.authenticate(plan)
  if worker.digest(protocol)!=expected or worker.digest(ROOT/POLICY)!=POLICY_SHA:raise ValueError('Protocol or policy changed')
  for name,digest in plan['approval_sha256'].items():
   if worker.digest(ROOT/name)!=digest or json.loads((ROOT/name).read_text())['passed'] is not True:raise ValueError('Passed approval pin changed')
 authenticate();os.umask(0o077);os.sched_setaffinity(0,{0});resource.setrlimit(resource.RLIMIT_CORE,(0,0))
 output=ROOT/plan['run_directory'];record=ROOT/'runs/cytoplasmic_resources_v2_launch.json'
 log=ROOT/'runs/cytoplasmic_resources_v2.log';exit_path=ROOT/'runs/cytoplasmic_resources_v2_exit.json'
 if any(p.exists() or p.is_symlink() for p in [output,record,log,exit_path,PRIVATE]):raise ValueError('Fresh run and journal required')
 peak=[0];cpu_peak=[0.];last=[0.];snapshot={}
 def probe(prelaunch=False,force=False):
  rss=0
  for pid in [os.getpid(),*[p['pid'] for p in watch.owned_descendants()]]:
   try:rss+=int((Path('/proc')/str(pid)/'statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
   except (FileNotFoundError,ProcessLookupError):pass
  peak[0]=max(peak[0],rss)
  cpu_peak[0]=max(cpu_peak[0],owned_cpu_seconds(watch))
  if cpu_peak[0]>3300:raise ValueError('Cumulative owned CPU cap')
  if rss>4294967296:raise ValueError('Owned aggregate RSS cap')
  if not force and time.monotonic()-last[0]<.5:return
  authenticate();policy=json.loads((ROOT/POLICY).read_text())
  paths=[PRIVATE,*PRIVATE.rglob('*')] if PRIVATE.exists() else []
  for p in paths:
   s=p.lstat()
   if p.is_symlink() or s.st_uid!=1000 or s.st_mode&0o777!=(0o700 if p.is_dir() else 0o600) or (p.is_file() and s.st_nlink!=1):raise ValueError('Private journal identity/mode')
  private=max(sum(p.stat().st_size for p in paths),sum(p.stat().st_blocks*512 for p in paths))
  code=sum((ROOT/n).stat().st_size for n in plan['phase_files'] if (ROOT/n).is_file())
  project=sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file());free=shutil.disk_usage(ROOT).free
  memory=next(int(s.split()[1])*1024 for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:'))
  future=budget_forecast(policy,code=code,project=project,free=free,memory=memory,private=private,prelaunch=prelaunch)
  snapshot.clear();snapshot.update(code_bytes=code,project_bytes=project,root_free_bytes=free,MemAvailable_bytes=memory,private_bytes=private,**future)
  last[0]=time.monotonic()
 probe(prelaunch=True,force=True)
 command=[str(ROOT/'.venv/bin/python'),'-B',str(ROOT/'scripts/run_python.py'),'-B',str(ROOT/'scripts/run_cytoplasmic_resources_v2.py'),'--run',str(protocol),'--sha256',expected]
 with record.open('x') as f:json.dump({'command':command,'protocol_sha256':expected,'approval_sha256':plan['approval_sha256'],'resources_before':snapshot,'resource_admission':True,'native_model_called':False},f,separators=(',',':'));f.write('\n')
 try:result=watch.supervised(command,log,wall_seconds=3540,grace_seconds=5,probe=probe,log_cap=65536)
 except Exception as error:result={'passed':False,'supervisor_error':type(error).__name__+': '+str(error),'owned_descendants_remaining_at_exit':watch.owned_descendants()}
 try:
  probe(force=True);summary=output/'summary.json'
  if json.loads(summary.read_text())['passed'] is not True:raise ValueError('Worker assessment failed')
  result.update(all_input_pins_unchanged=True,summary_sha256=worker.digest(summary))
 except Exception as error:result.update(passed=False,integrity_or_assessment_error=type(error).__name__+': '+str(error))
 result.update(protocol_sha256=expected,approval_sha256=plan['approval_sha256'],launch_sha256=worker.digest(record),resources_after=snapshot,aggregate_RSS_peak_bytes=peak[0],cumulative_owned_CPU_peak_seconds=cpu_peak[0])
 body=(json.dumps(result,separators=(',',':'),allow_nan=False)+'\n').encode()
 current=sum((ROOT/n).stat().st_size for n in plan['phase_files'] if (ROOT/n).is_file())
 if len(body)>16384 or current+len(body)>plan['maximum_code_bytes']:raise ValueError('Bounded outer exit receipt; private returns preserved')
 with exit_path.open('xb') as f:f.write(body)
 print(json.dumps({'passed':result['passed'],'exit_sha256':worker.digest(exit_path)}))
 return int(not result['passed'])
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--protocol',required=True);p.add_argument('--sha256',required=True);a=p.parse_args()
 raise SystemExit(launch(a.protocol,a.sha256))
