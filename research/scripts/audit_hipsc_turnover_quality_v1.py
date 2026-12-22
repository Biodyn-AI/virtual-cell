"""Fit-score/growth diagnostics, never a quality-validation or adoption claim."""
from fractions import Fraction as F
import unittest
from decimal import Decimal, localcontext
import hashlib,json,os,resource,shutil,sys,time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
SOURCE_CAP=12288
LIMITS={'CPU_seconds':30,'whole_wall_seconds':60,'RSS_bytes':268435456,
 'prelaunch_MemAvailable_bytes':7516192768,'live_MemAvailable_bytes':6442450944,'CPU_affinity':[0],'core_limit':0}
PHASE='hipsc_turnover_quality_v1'
SELF='scripts/audit_hipsc_turnover_quality_v1.py'
REGISTER='code_history/review_hipsc_turnover_quality_root_v1.py'
REVIEWER='code_history/review_hipsc_turnover_quality_saved_v1.py'
RECIPE='models/hipsc_turnover_quality_v1.json'
DRAFT='models/hipsc_turnover_quality_draft_v1.json'
PEER='results/hipsc_turnover_quality_prelaunch_review_v1.json'
RESULT='results/hipsc_turnover_quality_v1.json'
FILES=[SELF,REGISTER,REVIEWER,'results/hipsc_turnover_quality_saved_review_v1.json',DRAFT,RECIPE,PEER,RESULT,
       'results/hipsc_turnover_quality_preservation_v1.json']
PARENT='results/hipsc_turnover_census_v1.json'
POLICY='results/resource_budget_phase_v89.json'
FIXED={POLICY:'ec8775d89138a52d9d7fed205f49fa6c45f09047ff100bc2415c9c5db47d77f5',
 'models/hipsc_turnover_census_v1.json':'ea30a545e6c38509465f91eaca8064d1cda2b7740ba7394d5ba111e8011d97b5',
 PARENT:'1f05bd0518bcbc381c49c048d5a21c16c942444b5d7787f24e71da1f24cf9589',
 'results/hipsc_turnover_census_saved_review_v1.json':'0c212c1b787be927307ccf2661e2ea93597e6ddce29bae3a3789bba95cb240c6',
 'results/hipsc_turnover_census_preservation_v1.json':'79334068cefff1910c0e14911c3ffb769b22ddbb94afbf988ac966f5b28e9c1f'}
INPUTS=[*FIXED,SELF,REGISTER,REVIEWER]
CACHE=Path('/home/ubuntu/.cache/vhcell-hipsc-turnover-census-v1')
LEDGER={'selected_rows.jsonl':{'bytes':387685,'sha256':'38487e1027e533ea7c55baa65174d6f28656aaaaf7cade6679eeda1eb3b12c31'},
 'inventory.json':{'bytes':2318,'sha256':'332f20a5f3d9a199c76e0a5e7a7a44e6347e240265dd5c7acbd07e9d5fe1b00f'}}

def need(ok,code):
    if not ok: raise ValueError(code)

def encoded(value): return (json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path): return json.loads(Path(path).read_bytes())

def recipe_contract():
    with localcontext() as context:
        context.prec=80; reference=str(Decimal(2).ln())
    return {'schema':'hipsc_turnover_quality_recipe_v1','phase_files':FILES,'rows':1931,'R2_cutoff':'4/5',
        'ledger':{'path':str(CACHE),'files':LEDGER},'ln2_reference80':reference,'band_per_h':'1e-60',
        'maximum_code_bytes':49152,'maximum_source_bytes':SOURCE_CAP,'maximum_result_bytes':4096,'new_private_bytes':0,'limits':LIMITS,
        'scope':'All-row fit-score/growth counts; no filtering, demand subtotals or biological adoption.'}

def value(record,index):
    if record['formula_mask']&(1<<index) or record['types'][index] not in ('n','str','s','inlineStr') \
        or any(issue[0]==index for issue in record['issues']): return None
    try: return F(record['values'][index])
    except (ValueError,TypeError,ZeroDivisionError): return None

def growth(k,center,band):
    return 'invalid_k' if k is None else 'below_band' if k<center-band else 'above_band' if k>center+band else 'near_boundary'

def diagnostics(records,reference,band):
    bins=('lt','eq','gt','invalid'); categories=('below_band','near_boundary','above_band','invalid_k')
    counts=dict.fromkeys(bins,0)
    cross={str(t):{b:dict.fromkeys(categories,0) for b in bins} for t in (24,36)}
    rows=0
    for record in records:
        rows+=1; r2,k=value(record,3),value(record,2)
        b='invalid' if r2 is None else 'lt' if r2<F(4,5) else 'gt' if r2>F(4,5) else 'eq'
        counts[b]+=1
        for t in (24,36): cross[str(t)][b][growth(k,reference/t,band)]+=1
    return {'rows':rows,'R2_counts':counts,'crosstab':cross}

def weighted_ratio(summary):
    n=summary['numeric_stats']['Protein_CopyNumber']; nk=summary['row_weighted_products']['N_times_k']
    need(n['complete'] is True and nk['complete'] is True and F(n['sum'])>0,'COMPLETE_PUBLIC_SUMS')
    exact=F(nk['sum'])/F(n['sum'])
    with localcontext() as context:
        context.prec=80; approximate=str(Decimal(exact.numerator)/Decimal(exact.denominator))
    return {'exact_per_h':str(exact),'approx_per_h':approximate,'uniform_N_scale_cancels':True}

def verify(pins):
    for name,checksum in pins.items():
        path=ROOT/name
        need(not Path(name).is_absolute() and '..' not in Path(name).parts and not path.is_symlink()
             and path.is_file() and digest(path)==checksum,'PUBLIC_PIN')

def snapshot():
    state=CACHE.lstat()
    need(CACHE.is_dir() and not CACHE.is_symlink() and CACHE.resolve()==CACHE and state.st_uid==os.getuid()
         and state.st_mode&0o777==0o700 and {p.name for p in CACHE.iterdir()}==set(LEDGER),'LEDGER_DIRECTORY')
    for name,expected in LEDGER.items():
        path=CACHE/name; state=path.lstat()
        need(path.is_file() and not path.is_symlink() and state.st_uid==os.getuid() and state.st_nlink==1
             and state.st_mode&0o777==0o600 and state.st_size==expected['bytes'] and digest(path)==expected['sha256'],'LEDGER_PIN_MODE')

def guard(extra=0,pre=False):
    policy=read(ROOT/POLICY)
    phase=sum((ROOT/n).stat().st_size for n in FILES if (ROOT/n).is_file())+extra
    future=49152-phase+sum(v['remaining_bytes'] for k,v in policy['open_phases'].items() if k!=PHASE)+policy['reserved_future_output_bytes']
    project=sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())+extra
    mem=next(int(s.split()[1])*1024 for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:'))
    usage=resource.getrusage(resource.RUSAGE_SELF)
    need((ROOT/SELF).stat().st_size<=SOURCE_CAP and phase<=49152 and project+future<policy['maximum_project_path_visible_bytes']
         and shutil.disk_usage(ROOT).free-extra-future-sum(policy['new_private_caches'].values())>=policy['minimum_filesystem_free_bytes']
         and mem>=LIMITS['prelaunch_MemAvailable_bytes' if pre else 'live_MemAvailable_bytes']
         and usage.ru_maxrss*1024<=LIMITS['RSS_bytes'] and usage.ru_utime+usage.ru_stime<LIMITS['CPU_seconds'],'RESOURCES')

def ledger_rows():
    with (CACHE/'selected_rows.jsonl').open('rb') as stream:
        count=0
        for count,line in enumerate(stream,1):
            need(line.endswith(b'\n'),'INCOMPLETE_JSONL')
            record=json.loads(line)
            need(record['row']==count+1 and len(record['values'])==len(record['types'])==7,'ROW_ORDER')
            yield record
        need(count==1931,'ALL_ROWS')

def main(recipe_sha):
    started=time.monotonic(); os.umask(0o077); os.sched_setaffinity(0,{0})
    resource.setrlimit(resource.RLIMIT_CORE,(0,0)); resource.setrlimit(resource.RLIMIT_CPU,(LIMITS['CPU_seconds'],)*2)
    need(digest(ROOT/RECIPE)==recipe_sha,'RECIPE_SHA')
    plan=read(ROOT/RECIPE); contract=recipe_contract()
    need(all(plan.get(k)==v for k,v in contract.items()) and plan['status']=='FROZEN'
         and set(plan['input_sha256'])==set(INPUTS) and set(plan['approval_sha256'])=={PEER}
         and all(plan['input_sha256'][k]==v for k,v in FIXED.items()),'FROZEN_RECIPE')
    pins={**plan['input_sha256'],**plan['approval_sha256'],RECIPE:recipe_sha}; verify(pins)
    need(read(ROOT/PEER)['passed'] is True and not (ROOT/RESULT).exists(),'APPROVAL_FRESH_OUTPUT')
    guard(pre=True); snapshot()
    parent=read(ROOT/PARENT); summary=parent['summary']
    need(parent['passed'] is True and parent['census_completed'] is True and summary['rows']==1931
         and summary['unmatched_growth_sensitivity']['ln2_decimal_precision80']==plan['ln2_reference80']
         and F(summary['unmatched_growth_sensitivity']['ambiguity_band_per_h'])==F(plan['band_per_h']),'ACCEPTED_REFERENCE')
    report=diagnostics(ledger_rows(),F(plan['ln2_reference80']),F(plan['band_per_h']))
    report.update(schema='hipsc_turnover_quality_result_v1',passed=True,recipe_sha256=recipe_sha,
        normalized_ratio=weighted_ratio(summary),ln2_reference80=plan['ln2_reference80'],band_per_h=plan['band_per_h'],
        all_input_pins_unchanged=True,all_ledger_bytes_modes_unchanged=True,quality_filter_applied=False,
        growth_context_matched=False,rate_subtraction_performed=False,biological_adoption=False,
        new_HTTP_model_LP_ODE_fit_calls=0)
    snapshot(); verify(pins); payload=encoded(report)
    need(len(payload)<=4096 and time.monotonic()-started<LIMITS['whole_wall_seconds'],'OUTPUT_WALL_CAP'); guard(len(payload))
    handle=os.open(ROOT/RESULT,os.O_WRONLY|os.O_CREAT|os.O_EXCL|getattr(os,'O_NOFOLLOW',0),0o600)
    with os.fdopen(handle,'wb') as stream: need(stream.write(payload)==len(payload),'OUTPUT_WRITE')
    print(json.dumps({'passed':True,'result_sha256':digest(ROOT/RESULT)}))

def row(index,r2,k):
    return {'row':index,'values':['G','P',k,r2,'1','1','1'],'types':['str']*7,'formula_mask':0,'issues':[]}

class Manufactured(unittest.TestCase):
    def test_exact_R2_and_all_row_cross_bins(self):
        rows=[row(2,'0.79','0'),row(3,'0.8','1'),row(4,'0.81',None),row(5,None,'0')]
        report=diagnostics(rows,F(693,1000),F(1,10**60))
        self.assertEqual(report['R2_counts'],dict(lt=1,eq=1,gt=1,invalid=1))
        self.assertEqual(sum(sum(cell.values()) for cell in report['crosstab']['24'].values()),4)
    def test_growth_exact_band_and_invalid(self):
        center=F(1,24); band=F(1,10**60)
        self.assertEqual(growth(center,center,band),'near_boundary')
        self.assertEqual(growth(center-band,center,band),'near_boundary')
        self.assertEqual(growth(center-2*band,center,band),'below_band')
        self.assertEqual(growth(center+2*band,center,band),'above_band')
        self.assertEqual(growth(None,center,band),'invalid_k')
    def test_ratio_uniform_N_scale_and_incomplete_rejection(self):
        self.assertEqual((LIMITS['CPU_seconds'],LIMITS['whole_wall_seconds'],LIMITS['RSS_bytes']),(30,60,268435456))
        for scale in (1,7):
            summary={'numeric_stats':{'Protein_CopyNumber':{'complete':True,'sum':str(30*scale)}},
                'row_weighted_products':{'N_times_k':{'complete':True,'sum':str(50*scale)}}}
            self.assertEqual(weighted_ratio(summary)['exact_per_h'],'5/3')
        summary['numeric_stats']['Protein_CopyNumber']['complete']=False
        with self.assertRaises(ValueError): weighted_ratio(summary)

if __name__=='__main__':
    if sys.argv[1:]==['--self-test']: unittest.main(argv=[sys.argv[0]])
    else:
        need(len(sys.argv)==2,'REPLAY_RECIPE_SHA_REQUIRED'); main(sys.argv[1])

