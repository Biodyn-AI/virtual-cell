"""Launch one frozen shared-stock reference acquisition under owned guards."""
import argparse
import importlib.util
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import shutil
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
POLICY='results/resource_budget_phase_v47.json'
POLICY_SHA='1f776c1c65ae869b7003656852251a195ecd2e3285a675cc301f9fa76e5316ad'
PRIVATE=Path('/home/ubuntu/.cache/vhcell-shared-stock-encoding-v1')
APPROVALS=('results/shared_stock_encoding_root_review_v1.json','results/shared_stock_encoding_prelaunch_review_v1.json')


def load(name):
 spec=importlib.util.spec_from_file_location(name,ROOT/'scripts'/(name+'.py'))
 module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


# Authenticate the reused helper before importing it; never run its launcher.
OWNED_CPU_HELPER_SHA='0d11c233949a3431798f6bce1fdbb1c163f8e9b4112284b7e4436f33d38a07b5'
def authenticate_cpu_helper():
 if hashlib.sha256((ROOT/'scripts/launch_cytoplasmic_resources_v2.py').read_bytes()).hexdigest()!=OWNED_CPU_HELPER_SHA:
  raise ValueError('Unchanged owned CPU helper required')
authenticate_cpu_helper()
owned_cpu_seconds=load('launch_cytoplasmic_resources_v2').owned_cpu_seconds


def budget_forecast(policy,*,code,project,free,memory,private,prelaunch=False):
 cap=policy['open_phases']['shared_stock_encoding_v1']['maximum_complete_project_bytes']
 other=sum(v['remaining_bytes'] for name,v in policy['open_phases'].items() if name!='shared_stock_encoding_v1')
 future=cap-code+other+policy['reserved_future_output_bytes'];remaining_private=3145728-private
 other_private=sum(value for name,value in policy.get('new_private_caches',{}).items() if name!=str(PRIVATE))
 if min(code,project,free,memory,private)<0 or code>cap or private>3145728:
  raise ValueError('Complete source phase or new private cap')
 if project+future>=policy['maximum_project_path_visible_bytes'] or free-future-remaining_private-other_private<policy['minimum_filesystem_free_bytes']:
  raise ValueError('Project cap or filesystem-free floor')
 if memory<(7 if prelaunch else 6)*1024**3:raise ValueError('Available-memory floor')
 return {'remaining_project_bytes':future,'remaining_private_bytes':remaining_private,'other_reserved_private_bytes':other_private}


class LiveGuard:
 """Sample owned CPU/RSS every tick; rate-limit slower resource-floor checks."""
 def __init__(self,read_fast,read_floors,*,maximum_cpu,maximum_rss,clock=time.monotonic):
  self.read_fast,self.read_floors=read_fast,read_floors
  self.maximum_cpu,self.maximum_rss=maximum_cpu,maximum_rss
  self.clock=clock;self.last_floor=-math.inf;self.cpu_peak=0.;self.rss_peak=0;self.snapshot={}
 def __call__(self,force=False):
  rss,cpu=self.read_fast()
  if not math.isfinite(cpu) or cpu<0 or rss<0:raise ValueError('Invalid owned resource reading')
  self.rss_peak=max(self.rss_peak,rss);self.cpu_peak=max(self.cpu_peak,cpu)
  if self.cpu_peak>self.maximum_cpu:raise ValueError('Cumulative owned CPU cap')
  if rss>self.maximum_rss:raise ValueError('Owned aggregate RSS cap')
  now=self.clock()
  if force or now-self.last_floor>=1.:
   self.snapshot=self.read_floors();self.last_floor=now


def private_stat_usage(prefix):
 """Measure only this flat owned journal; never hash live arrays in a probe."""
 if not prefix.exists():return 0
 if prefix.is_symlink() or not prefix.is_dir():raise ValueError('Canonical private directory required')
 paths=[prefix,*prefix.iterdir()];logical=allocated=0
 if any(path.name!='batch.gb' for path in paths[1:]):raise ValueError('Only the registered raw batch is permitted')
 for path in paths:
  st=path.lstat()
  if path.is_symlink() or st.st_uid!=os.getuid() or st.st_mode&0o777!=(0o700 if path==prefix else 0o600):
   raise ValueError('Owned private journal modes required')
  if path!=prefix and (not path.is_file() or st.st_nlink!=1):raise ValueError('Flat regular private journal required')
  logical+=st.st_size;allocated+=st.st_blocks*512
 return max(logical,allocated)


def launch(protocol,expected):
 sys.path.insert(0,str(ROOT/'scripts'))
 worker=load('run_shared_stock_encoding_v1');watch=load('supervise_lm_payloads')
 plan=json.loads(Path(protocol).read_text());worker.require_plan(plan)
 def authenticate():
  authenticate_cpu_helper();worker.authenticate(plan)
  if worker.digest(protocol)!=expected or worker.digest(ROOT/POLICY)!=POLICY_SHA:raise ValueError('Frozen protocol/policy changed')
  if set(plan['approval_sha256'])!=set(APPROVALS):raise ValueError('Root and peer approvals required')
  for name,checksum in plan['approval_sha256'].items():
   if worker.digest(ROOT/name)!=checksum or json.loads((ROOT/name).read_text())['passed'] is not True:raise ValueError('Passed approval changed')
 authenticate();policy=json.loads((ROOT/POLICY).read_text())
 os.umask(0o077);os.sched_setaffinity(0,{0});resource.setrlimit(resource.RLIMIT_CORE,(0,0))
 output=ROOT/plan['run_directory'];launch_path=ROOT/'runs/shared_stock_encoding_v1_launch.json'
 log=ROOT/'runs/shared_stock_encoding_v1.log';exit_path=ROOT/'runs/shared_stock_encoding_v1_exit.json'
 if any(p.exists() or p.is_symlink() for p in (output,launch_path,log,exit_path,PRIVATE)):
  raise ValueError('Fresh continuation outputs required')
 initial_project=sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())
 initial_code=sum((ROOT/n).stat().st_size for n in plan['phase_files'] if (ROOT/n).is_file())
 def floors(prelaunch=False):
  code=sum((ROOT/n).stat().st_size for n in plan['phase_files'] if (ROOT/n).is_file())
  private=private_stat_usage(PRIVATE)
  free=shutil.disk_usage(ROOT).free
  memory=next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))
  # Other phases' complete remaining allowances stay reserved. Their writers
  # enforce those caps; fresh actual project walks occur at worker boundaries.
  project=initial_project+max(0,code-initial_code)
  future=budget_forecast(policy,code=code,project=project,free=free,memory=memory,private=private,prelaunch=prelaunch)
  return {'code_bytes':code,'project_base_plus_owned_growth_bytes':project,'root_free_bytes':free,
   'MemAvailable_bytes':memory,'private_bytes':private,**future}
 def fast():
  rss=0
  for pid in [os.getpid(),*[entry['pid'] for entry in watch.owned_descendants()]]:
   try:rss+=int((Path('/proc')/str(pid)/'statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
   except (FileNotFoundError,ProcessLookupError):pass
  return rss,owned_cpu_seconds(watch)
 before=floors(prelaunch=True)
 live=LiveGuard(fast,floors,maximum_cpu=60,maximum_rss=536870912);live(force=True)
 command=[str(ROOT/'.venv/bin/python'),'-B',str(ROOT/'scripts/run_python.py'),'-B',
  str(ROOT/'scripts/run_shared_stock_encoding_v1.py'),'--run',str(protocol),'--sha256',expected]
 with launch_path.open('x') as stream:
  json.dump({'command':command,'protocol_sha256':expected,'approval_sha256':plan['approval_sha256'],
   'resources_before':before,'resource_admission':True,'native_model_called':False},stream,separators=(',',':'));stream.write('\n')
 try:
  outcome=watch.supervised(command,log,wall_seconds=120,grace_seconds=5,probe=live,log_cap=16384)
 except Exception as error:
  outcome={'passed':False,'supervisor_error':type(error).__name__+': '+str(error),'owned_descendants_remaining_at_exit':watch.owned_descendants()}
 try:
  authenticate();live(force=True);summary=output/'summary.json'
  if json.loads(summary.read_text())['passed'] is not True:raise ValueError('Worker assessment failed')
  outcome.update(all_input_pins_unchanged=True,summary_sha256=worker.digest(summary))
 except Exception as error:
  outcome.update(passed=False,integrity_or_assessment_error=type(error).__name__+': '+str(error))
 outcome.update(protocol_sha256=expected,approval_sha256=plan['approval_sha256'],
  launch_sha256=worker.digest(launch_path),resources_after=live.snapshot,
  aggregate_RSS_peak_bytes=live.rss_peak,cumulative_owned_CPU_peak_seconds=live.cpu_peak)
 payload=(json.dumps(outcome,separators=(',',':'),allow_nan=False)+'\n').encode()
 spent=sum((ROOT/n).stat().st_size for n in plan['phase_files'] if (ROOT/n).is_file())
 if len(payload)>8192 or spent+len(payload)>plan['maximum_code_bytes']:raise ValueError('Bounded exit receipt; all exposed returns retained')
 with exit_path.open('xb') as stream:stream.write(payload)
 print(json.dumps({'passed':outcome['passed'],'exit_sha256':worker.digest(exit_path)}))
 return int(not outcome['passed'])


if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--protocol',required=True);parser.add_argument('--sha256',required=True)
 args=parser.parse_args();raise SystemExit(launch(args.protocol,args.sha256))
