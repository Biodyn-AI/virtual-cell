"""Manufactured-only DUSP6 replay checks; no real source or model is read."""
from fractions import Fraction
import importlib.util
from pathlib import Path
import struct

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    'independent_dusp6_review', ROOT/'code_history/review_dusp6_signal_demand_replay_saved_v1.py')
reviewer = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(reviewer)


def test_all_source_differences_are_exact_selected_binary64_without_rate_or_volume_rescaling():
    times = [float(i*60) for i in range(10)]
    histories = [[float(i)*scale for i in range(10)] for scale in (0.1, 0.2, 0.3, 0.4)]
    audit = reviewer.source_intervals(times, histories)
    assert audit['interval_source_seconds'] == [Fraction(60)]*9
    assert audit['interval_minutes'] == [Fraction(1)]*9
    assert audit['requests'] == [[Fraction.from_float(row[i+1])-Fraction.from_float(row[i])
                                  for i in range(9)] for row in histories]
    assert sum(audit['requests'][0], Fraction()) == Fraction.from_float(histories[0][-1])
    changed = [row[:] for row in histories];changed[1][5] = changed[1][4]/2
    with pytest.raises(ValueError, match='NEGATIVE_SOURCE_INCREMENT'):
        reviewer.source_intervals(times, changed)
    for bad_times in ([0.0]*10, times[:-1], [*times[:-1], float('inf')]):
        with pytest.raises(ValueError):reviewer.source_intervals(bad_times, histories)
    with pytest.raises(ValueError):reviewer.source_intervals(times, histories[:3])


def test_full_factorial_schedule_keeps_source_and_metabolic_tolerances_distinct():
    layout = reviewer.segment_layout()
    assert len(layout) == 164 and len({r['label'] for r in layout}) == 164
    assert sum(r['records'] for r in layout) == 1336
    demands = [r for r in layout if r['kind'] == 'demand']
    controls = [r for r in layout if r['kind'] == 'zero']
    assert len(demands) == 144 and len(controls) == 18
    assert {r['source_case'] for r in demands} == set(reviewer.SOURCE_CASES)
    assert all(r['records'] == 8 for r in demands+controls)
    for accuracy in ('coarse', 'fine'):
        for case in reviewer.SOURCE_CASES:
            for placement in ('begin', 'end'):
                rows = [r for r in demands if (r['accuracy'],r['source_case'],r['placement']) ==
                        (accuracy,case,placement)]
                assert [r['interval'] for r in rows] == list(range(9))
                assert all(r['jump_after_segment'] is (placement == 'end') for r in rows)
    assert any(r['interval'] == 8 and r['placement'] == 'end' and r['jump_after_segment']
               for r in demands)


def test_common_extent_atomic_jump_preserves_zero_bits_and_exposes_every_shortfall():
    names = ('ATP','AMP','PPi_accounting','NTP','NDP','Phosphate','ADP','Glucose_media')
    before = dict(zip(names,(1.0,0.0,0.0,1.0,0.0,0.0,-0.0,3.0)))
    vector = {'ATP':-2,'AMP':2,'PPi_accounting':2,'NTP':-1,'NDP':1,'Phosphate':1,
              'amino_acid':-1,'water':-2,'proton':3,'chain':1}
    tracked = {n:n for n in names[:6]};owners = {'amino_acid':'AA','water':'water','proton':'proton','chain':'product'}
    observed = reviewer.expected_jump(before,vector,tracked,owners,Fraction(1),Fraction(1))
    assert observed['transaction']['requested_extent'] == Fraction(1)
    assert observed['transaction']['max_tracked_extent'] == Fraction(1,2)
    assert observed['transaction']['applied_extent'] == Fraction(1,2)
    assert observed['transaction']['shortfall_extent'] == Fraction(1,2)
    assert observed['transaction']['full_requested_pulse_applied'] is False
    assert observed['transaction']['limiting_pools'] == ['ATP']
    assert observed['after']['ATP'] == 0.0 and observed['after']['AMP'] == 1.0
    assert observed['after']['PPi_accounting'] == 1.0
    assert struct.pack('<d',observed['after']['ADP']) == struct.pack('<d',-0.0)
    assert observed['after']['Glucose_media'] == 3.0
    assert observed['transaction']['boundary_changes']['chain'] == Fraction(1,2)
    assert observed['transaction']['physical_synthesis_completion_proven'] is False
    zero = reviewer.expected_jump(before,vector,tracked,owners,Fraction(),Fraction(1))
    assert all(struct.pack('<d',zero['after'][n]) == struct.pack('<d',before[n]) for n in names)
    assert zero['transaction']['shortfall_extent'] == 0
    with pytest.raises(ValueError):reviewer.expected_jump(before,vector,tracked,owners,Fraction(-1),Fraction(1))
    with pytest.raises(ValueError):reviewer.expected_jump(before,vector,tracked,owners,Fraction(1),Fraction())


def npy_fixture(shape, *, byte=False, fill=0.0):
    import math
    header = repr({'descr':'|u1' if byte else '<f8','fortran_order':False,'shape':shape}).encode('ascii')
    header += b' '*((-(10+len(header)+1))%64)+b'\n'
    body = (b'x' if byte else struct.pack('<d',fill))*math.prod(shape)
    return b'\x93NUMPY\x01\x00'+struct.pack('<H',len(header))+header+body


def npz_fixture(entries, *, stored=False):
    import io,zipfile
    output=io.BytesIO()
    with zipfile.ZipFile(output,'w',compression=zipfile.ZIP_STORED if stored else zipfile.ZIP_DEFLATED) as z:
        for name,payload in entries:z.writestr(name+'.npy',payload)
    return output.getvalue()


def test_complete_929_namespace_and_partial_prefixes_are_bounded_without_old_namespace_changes():
    helpers=reviewer.load_generic_helpers()
    names=reviewer.allowed_members();assert len(names)==929
    entries=[]
    for name in sorted(names):
        if name.endswith('_json'):value=npy_fixture((2,),byte=True)
        elif name.endswith('_states'):value=npy_fixture((28,8))
        elif name.endswith('_rates'):value=npy_fixture((17,8))
        elif name.endswith('_times') or name=='source_times':value=npy_fixture((8,))
        elif name=='source_births':value=npy_fixture((4,10))
        else:value=npy_fixture((28,))
        entries.append((name,value))
    arrays=reviewer.read_owned_arrays(npz_fixture(entries),helpers)
    assert set(arrays)==names and arrays['initial']['shape']==(28,)
    partial=reviewer.read_owned_arrays(npz_fixture(entries[:3]),helpers)
    assert set(partial)=={n for n,_ in entries[:3]}
    with pytest.raises(ValueError):reviewer.read_owned_arrays(npz_fixture(entries[:1]*2),helpers)
    with pytest.raises(ValueError):reviewer.read_owned_arrays(npz_fixture([('not_owned',npy_fixture((1,)))]),helpers)
    with pytest.raises(ValueError):reviewer.read_owned_arrays(npz_fixture([('coarse_no_EGF_begin_i0_jump_receipt_json',npy_fixture((32769,),byte=True))]),helpers)
    with pytest.raises(ValueError):reviewer.read_owned_arrays(npz_fixture([('source_driver_json',npy_fixture((16385,),byte=True))]),helpers)
    assert reviewer.read_owned_arrays(npz_fixture([('shared_recipe_json',npy_fixture((65536,),byte=True))]),helpers)['shared_recipe_json']['shape']==(65536,)


def typed_npy(shape,dtype,body):
    header=repr({'descr':dtype,'fortran_order':False,'shape':shape}).encode()
    header+=b' '*((-(10+len(header)+1))%64)+b'\n'
    return b'\x93NUMPY\x01\x00'+struct.pack('<H',len(header))+header+body


def source_fixture(layout, *, wrong_product=False):
    import math
    values={}
    for name,shape in [('states',(6,10,43)),('births',(6,10,6)),('rates',(6,10,6))]:
        body=bytearray(struct.pack('<d',float('nan'))*math.prod(shape))
        if name=='births':
            for case in range(4):
                for time in range(10):
                    offset=((case*10+time)*6+3)*8
                    body[offset:offset+8]=struct.pack('<d',float(time)*(case+1)*0.125)
        values[name]=typed_npy(shape,'<f8',bytes(body))
    values['times']=typed_npy((10,),'<f8',b''.join(struct.pack('<d',t) for t in layout['times']))
    for name,count,dtype,width in [('condition_ids',6,'|u1',1),('event_ids',6,'|u1',1),('state_ids',43,'<u2',2)]:
        values[name]=typed_npy((count,),dtype,b''.join(i.to_bytes(width,'little') for i in range(count)))
    for name in ('condition_labels','state_labels','event_labels','reaction_labels','product_labels'):
        labels=list(layout[name]);width=max(map(len,labels))
        if wrong_product and name=='product_labels':labels[3]='wrong'
        values[name]=typed_npy((len(labels),),'|S'+str(width),b''.join(x.encode().ljust(width,b'\0') for x in labels))
    return npz_fixture(list(values.items()),stored=True)


def test_source_full_metadata_barrier_before_exactly_40_selected_values(monkeypatch):
    import hashlib
    layout={'times':[float(i*60) for i in range(10)],'condition_labels':list(reviewer.SOURCE_CASES)+['extra','extra_tight'],
            'state_labels':['s'+str(i) for i in range(43)],
            'event_labels':['RNA0','protein0','RNA1','DUSP6_protein','RNA2','protein2'],
            'reaction_labels':['tc0','tl0','tc1','vTL92','tc2','tl2'],
            'product_labels':['r0','p0','r1','MKP3','r2','p2']}
    calls=[];original=reviewer.selected_source_value
    def selected(view,case,time,column):
        calls.append((case,time,column));return original(view,case,time,column)
    monkeypatch.setattr(reviewer,'selected_source_value',selected)
    payload=source_fixture(layout);identity={'bytes':len(payload),'sha256':hashlib.sha256(payload).hexdigest()}
    result=reviewer.select_source_archive(payload,layout,identity)
    assert calls==[(c,t,3) for c in range(4) for t in range(10)]
    assert result['births']==[[float(t)*(c+1)*.125 for t in range(10)] for c in range(4)]
    calls.clear();wrong=source_fixture(layout,wrong_product=True)
    with pytest.raises(ValueError):reviewer.select_source_archive(wrong,layout,{'bytes':len(wrong),'sha256':hashlib.sha256(wrong).hexdigest()})
    assert calls==[]
    with pytest.raises(ValueError):reviewer.select_source_archive(payload,layout,{'bytes':len(payload),'sha256':'0'*64})
    assert calls==[]


def recipe_fixture():
    alphabet='ACDEFGHIKLMNPQRSTVWY'
    bindings={a:(a+'_free',a+'_charged',a+'_empty','c') for a in alphabet}
    currencies={r:(r+'_id','c','synthetic') for r in ('ATP','AMP','PPi','GTP','GDP','Pi','water','proton')}
    counts={a:2 if a=='A' else 0 for a in alphabet}
    reference={'kind':'protein','event':'DUSP6_protein','reference':'synthetic','length':2,
               'sequence_sha256':'a'*64,'counts':counts}
    models=[]
    for context in ('REGP20','Human2_Ham'):
        rows=[]
        for a,(free,charged,empty,_) in bindings.items():
            terms={free:-1,charged:1,empty:-1,currencies['ATP'][0]:-1,currencies['AMP'][0]:1,currencies['PPi'][0]:1}
            producer={'reaction':'charge_'+a,'native_charger':True,'direction':'forward','boundary':False,
                      'charged_coefficient_in_direction':1,'stoichiometry':terms}
            rows.append({'aa':a,'charged_id':charged,'empty_id':empty,'producers':[producer]})
        models.append({'model':context,'amino_acids':rows})
    return reference,bindings,currencies,{'models':models}


def test_full_recipe_and_compact_jump_receipt_rebuild_without_pten_constants():
    import copy
    helpers=reviewer.load_generic_helpers();reference,bindings,currencies,evidence=recipe_fixture()
    recipe=reviewer.expected_recipe(reference,bindings,currencies,evidence,'synthetic_DUSP6_chain',helpers)
    assert recipe['net_terms']==sorted([['ATP_id',-2],['AMP_id',2],['PPi_id',2],['GTP_id',-2],
        ['GDP_id',2],['Pi_id',2],['water_id',-3],['proton_id',4],['A_free',-2],['synthetic_DUSP6_chain',1]])
    assert len(recipe['chargers'])==20 and len(recipe['cancelled_tRNA_terms'])==40
    assert recipe['gross_tRNA_availability_proven'] is False
    names=('ATP','AMP','PPi_accounting','NTP','NDP','Phosphate','ADP','Glucose_media')
    before=dict(zip(names,(1.0,0.0,0.0,1.0,0.0,0.0,-0.0,3.0)))
    context={'accuracy':'coarse','case':'no_EGF','placement':'end','interval':8}
    after,receipt=reviewer.expected_receipt(recipe,before,Fraction(1),Fraction(1),context,chain_id='synthetic_DUSP6_chain')
    assert receipt['transaction']['full_requested_pulse_applied'] is False
    assert receipt['transaction']['limiting_tracked_states']==['ATP','NTP']
    assert receipt['jump']['state_order']==list(names) and after['Glucose_media']==3.0
    reviewer.verify_receipt(receipt,recipe,before,after,Fraction(1),Fraction(1),context,chain_id='synthetic_DUSP6_chain')
    altered=copy.deepcopy(receipt);altered['transaction']['boundary_changes_sha256']='0'*64
    with pytest.raises(ValueError):reviewer.verify_receipt(altered,recipe,before,after,Fraction(1),Fraction(1),context,chain_id='synthetic_DUSP6_chain')
    altered_after=dict(after,ADP=0.0)
    with pytest.raises(ValueError):reviewer.verify_receipt(receipt,recipe,before,altered_after,Fraction(1),Fraction(1),context,chain_id='synthetic_DUSP6_chain')
    bad=copy.deepcopy(evidence);bad['models'][1]['amino_acids'][0]['producers'][0]['stoichiometry']['hidden_resource']=-1
    with pytest.raises(ValueError):reviewer.expected_recipe(reference,bindings,currencies,bad,'synthetic_DUSP6_chain',helpers)


def full_replay_fixture():
    import math,json
    helpers=reviewer.load_generic_helpers();reference,bindings,currencies,evidence=recipe_fixture()
    names=('ATP','ADP','AMP','NAD','NADH','NTP','NDP','Phosphocreatine','Creatine',
           'G6P','F6P','F16BP','GAP','DHAP','BPG','ThreePG','TwoPG','PEP','F26BP',
           'Glucose_media','Lactate_media','Phe','Glucose','Pyruvate','Lactate','Phosphate','Other')
    model={'state_names':names,'rate_names':tuple('r'+str(i) for i in range(17)),
           'initial':{n:1.0 for n in names},'stoichiometry':[[0]*17 for _ in names]}
    order=names+('PPi_accounting',);initial={**model['initial'],'PPi_accounting':0.0}
    recipe=reviewer.expected_recipe(reference,bindings,currencies,evidence,'synthetic_DUSP6_chain',helpers)
    view=lambda shape,data:helpers['read_npy'](typed_npy(shape,'<f8',b''.join(struct.pack('<d',v) for v in data)))
    arrays={'initial':view((28,),list(initial.values()))};records=[]
    for row in reviewer.segment_layout():
        n=row['records'];end=100.0 if row['kind']=='baseline' else 1.0
        times=[0.0]+[math.exp(math.log(1e-5)+(math.log(end)-math.log(1e-5))*i/(n-2)) for i in range(n-1)]
        times[1]=1e-5;times[-1]=end;label=row['label']
        arrays[label+'_times']=view((n,),times)
        arrays[label+'_states']=view((28,n),[v for v in initial.values() for _ in range(n)])
        arrays[label+'_rates']=view((17,n),[0.0]*(17*n))
        records.append({'label':label,'solver_returned':True,'rate_columns':n,'state_shape':[28,n],
                        'solver':{'success':True,'message':'synthetic','nfev':1,'njev':0,'nlu':0}})
        if row['kind']=='demand':
            context={'accuracy':row['accuracy'],'case':row['source_case'],'placement':row['placement'],
                     'interval':row['interval'],'shared_recipe_sha256':'s'*64}
            _,receipt=reviewer.expected_receipt(recipe,initial,Fraction(),Fraction(1),context,
                                               chain_id='synthetic_DUSP6_chain')
            arrays[label+'_jump_before']=arrays['initial'];arrays[label+'_jump_after']=arrays['initial']
            payload=reviewer.encoded(receipt);arrays[label+'_jump_receipt_json']=helpers['read_npy'](typed_npy((len(payload),),'|u1',payload),True)
    for name in ('source_driver_json','shared_recipe_json'):arrays[name]=helpers['read_npy'](typed_npy((3,),'|u1',b'{}\n'),True)
    arrays['source_births']=view((4,10),[0.0]*40);arrays['source_times']=view((10,),[float(i*60) for i in range(10)])
    return arrays,records,model,recipe,helpers


def test_complete_1336_column_replay_end_jump_and_partial_no_promotion():
    import copy
    arrays,records,model,recipe,helpers=full_replay_fixture();calls=[]
    def evaluate(state):calls.append(state);return {n:0.0 for n in model['rate_names']}
    args=(model,evaluate,recipe,[[Fraction()]*9 for _ in range(4)],[Fraction(1)]*9,Fraction(1),helpers)
    audit,receipts=reviewer.audit_trajectories(arrays,records,*args,chain_id='synthetic_DUSP6_chain',shared_recipe_sha256='s'*64)
    assert audit['complete'] is True and audit['returned_records']==audit['rate_columns_replayed']==len(calls)==1336
    assert audit['jumps_verified']==len(receipts)==144 and audit['numerical_criteria_passed'] is True
    assert all(v==0 for v in audit['maximum_scaled_errors'].values())
    broken=dict(arrays);del broken['fine_EGF_1nM_tight_end_i8_jump_after']
    with pytest.raises(ValueError):reviewer.audit_trajectories(broken,records,*args,chain_id='synthetic_DUSP6_chain',shared_recipe_sha256='s'*64)
    altered=dict(arrays);old=arrays['coarse_no_EGF_begin_i0_states'];body=bytearray(old['body']);body[:8]=struct.pack('<d',2.0);altered['coarse_no_EGF_begin_i0_states']={**old,'body':bytes(body)}
    with pytest.raises(ValueError):reviewer.audit_trajectories(altered,records,*args,chain_id='synthetic_DUSP6_chain',shared_recipe_sha256='s'*64)
    prefix={k:v for k,v in arrays.items() if k in ('initial','source_births','source_times','shared_recipe_json','source_driver_json') or k.startswith('coarse_baseline_')}
    partial,_=reviewer.audit_trajectories(prefix,records[:1],*args,chain_id='synthetic_DUSP6_chain',shared_recipe_sha256='s'*64)
    assert partial['complete'] is False and partial['returned_records']==20 and partial['maximum_scaled_errors'] is None
    assert partial['numerical_criteria_passed'] is False


def test_lossless_json_numbers_and_source_false_cannot_be_promoted():
    import json,math
    values=json.loads(json.dumps({'a':2,'b':2**54,'c':-7,'d':-0.0,'e':.125}))
    assert reviewer.number_bits(values['a'])==struct.pack('<d',2.0)
    assert reviewer.number_bits(values['b'])==struct.pack('<d',float(2**54))
    assert reviewer.number_bits(values['c'])==struct.pack('<d',-7.0)
    assert reviewer.number_bits(values['d'])==struct.pack('<d',-0.0)
    assert reviewer.number_bits(0)!=reviewer.number_bits(-0.0)
    for v in (True,False,2**53+1,10**1000,math.nan,math.inf,'2'):
        with pytest.raises(ValueError):reviewer.number_bits(v)
    audit={'complete':True,'numerical_criteria_passed':True,'returned_records':1336,'jumps_verified':144}
    receipts={str(i):{'transaction':{'full_requested_pulse_applied':i!=0}} for i in range(144)}
    source={'passed':True,'failure':None,'all_input_pins_unchanged_after':True,'source_raw_unchanged_after':True,
            'assessment':{'passed':True},'full_requested_pulse_applied':False,'limited_jumps':1}
    assert reviewer.validate_verdict(source,audit,receipts) is True
    assert reviewer.validate_verdict(dict(source,passed=False,failure={'code':'RESOURCE'}),audit,receipts) is False
    with pytest.raises(ValueError):reviewer.validate_verdict(dict(source,failure={'code':'LATE'}),audit,receipts)
    with pytest.raises(ValueError):reviewer.validate_verdict(source,dict(audit,complete=False),receipts)
    with pytest.raises(ValueError):reviewer.validate_verdict(dict(source,full_requested_pulse_applied=True),audit,receipts)


def manufactured_main_project(tmp_path,monkeypatch,scenario):
    """Exercise actual orchestration using only a private temporary API double."""
    import copy,json,os,sys
    root=tmp_path.resolve();calls=[];monkeypatch.setattr(reviewer,'ROOT',root)
    import resource,signal
    monkeypatch.setattr(os,'sched_setaffinity',lambda *_:None)
    monkeypatch.setattr(resource,'setrlimit',lambda *_:None)
    monkeypatch.setattr(signal,'signal',lambda *_:None)
    monkeypatch.setattr(signal,'setitimer',lambda *_:None)
    def write(name,value):
        p=root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(value if type(value) is bytes else reviewer.encoded(value));p.chmod(0o600);return p
    for name in reviewer.INPUTS:write(name,b'manufactured-owned-public-input')
    raw=write(reviewer.RAW,b'manufactured-journal');raw.parent.chmod(0o700)
    source_raw=write(reviewer.SOURCE_RAW,b'manufactured-source');source_raw.parent.chmod(0o700)
    source_identity=reviewer.file_identity(reviewer.SOURCE_RAW)
    monkeypatch.setattr(reviewer,'SOURCE_RAW_IDENTITY',source_identity)
    reference={k:v for k,v in reviewer.REFERENCE_DEFINITION.items() if k not in ('path','index')}
    write(reviewer.REFERENCE,{'references':[None,None,None,reference]});write(reviewer.CHARGERS,{})
    write(reviewer.VOLUME_SOURCE,{'passed':True,'source':{'cytoplasm_litre':reviewer.TARGET_VOLUME}})
    fixed={name:reviewer.file_identity(name)['sha256'] for name in reviewer.FIXED};monkeypatch.setattr(reviewer,'FIXED',fixed)
    profile={'schema':reviewer.PHASE,'metadata_contract_sha256':'m'*64,'phase_files':list(reviewer.FILES)}
    monkeypatch.setattr(reviewer,'profile_contract',lambda:copy.deepcopy(profile))
    draft={**profile,'status':'DRAFT','approval_sha256':{},'input_sha256':{name:reviewer.file_identity(name)['sha256'] for name in reviewer.INPUTS}}
    write(reviewer.DRAFT,draft);draft_sha=reviewer.file_identity(reviewer.DRAFT)['sha256']
    write(reviewer.PEER,{'passed':True,'draft_sha256':draft_sha,'metadata_contract_sha256':'m'*64});peer_sha=reviewer.file_identity(reviewer.PEER)['sha256']
    write(reviewer.ROOT_REVIEW,{'passed':True,'draft_sha256':draft_sha,'metadata_contract_sha256':'m'*64,'peer_sha256':peer_sha,'producer_sha256':draft['input_sha256'][reviewer.REGISTER]})
    plan={**draft,'status':'FROZEN','approval_sha256':{reviewer.PEER:peer_sha,reviewer.ROOT_REVIEW:reviewer.file_identity(reviewer.ROOT_REVIEW)['sha256']}}
    write(reviewer.PLAN,plan);plan_sha=reviewer.file_identity(reviewer.PLAN)['sha256']
    source={'schema':reviewer.PHASE+'_result','passed':scenario!='source_false',
        'failure':{'code':'SYNTHETIC_FAILED_SOURCE'} if scenario=='source_false' else None,
        'protocol_sha256':plan_sha,'peer_sha256':peer_sha,'metadata_contract_sha256':'m'*64,
        'input_sha256':draft['input_sha256'],'approval_sha256':plan['approval_sha256'],
        'raw_artifact':{'path':reviewer.RAW,**reviewer.file_identity(reviewer.RAW)},
        'nominal_parameters':{'manufactured':2},'assessment':{'passed':True},'all_input_pins_unchanged_after':True,
        'source_raw_unchanged_after':True,'full_requested_pulse_applied':True,'limited_jumps':0,
        'contrast':reviewer.CONTRAST,'clipping':False,'continuous_birth_completion_kinetics':False,
        'resource_feedback_to_expression':False,'timing_scenarios_are_bounds':False,'steady_state_claimed':False,
        'parameter_adoption':False,'physiological_prediction_supported':False,'boundary_or_gross_availability_proven':False,
        'new_private_bytes':0,'new_HTTP_calls':0,'new_native_signaling_solves':0,'LP_calls':0,
        'numerical_versions':{'numpy':'synthetic','scipy':'synthetic'},
        'numerical_module_origins':{n:str(root/'site'/n/'__init__.py') for n in ('numpy','scipy')}}
    if scenario=='source_binding':source['peer_sha256']='wrong'
    write(reviewer.RESULT,source);result_sha=reviewer.file_identity(reviewer.RESULT)['sha256']
    def packages(verify=False):
        calls.append(('packages',verify));return {n:{'version':'synthetic','site_root':str(root/'site')} for n in ('numpy','scipy')}
    monkeypatch.setattr(reviewer,'package_metadata',packages)
    monkeypatch.setattr(reviewer,'resources',lambda **kw:calls.append(('resources',kw)))
    monkeypatch.setattr(reviewer,'monitor_evidence',lambda *args:calls.append(('monitor',args[-1])) or {'synthetic':'sealed'})
    monkeypatch.setattr(reviewer,'source_layout',lambda:{'times_seconds':[]})
    monkeypatch.setattr(reviewer,'source_graph',lambda _:calls.append(('source_graph',True)))
    monkeypatch.setattr(reviewer,'select_source_archive',lambda *args:{'selected_values':40})
    monkeypatch.setattr(reviewer,'literal_registry',lambda:((),(),{},{}))
    monkeypatch.setattr(reviewer,'load_generic_helpers',lambda:{})
    model={'parameters':{'manufactured':2.0}};functions={'CRITERIA':{'manufactured':True}}
    monkeypatch.setattr(reviewer,'load_primary_model',lambda:(model,functions,reviewer.encoded(functions['CRITERIA'])))
    def replay(original,*args):
        calls.append(('replay',True));assert type(original['nominal_parameters']['manufactured']) is int
        if scenario=='mutated_input':write(reviewer.AUTHOR[0],b'changed-bound-input')
        return {'complete':True,'numerical_criteria_passed':True,'returned_records':1336,'rate_columns_replayed':1336,
            'jumps_verified':144,'maximum_scaled_errors':dict.fromkeys(('states','rates','cofactor_pools','formal_phosphate'),0.0)}, {
                str(i):{'transaction':{'full_requested_pulse_applied':True,'limited':False}} for i in range(144)},Fraction()
    monkeypatch.setattr(reviewer,'replay_saved',replay)
    if scenario=='existing_output':write(reviewer.OUTPUT,b'preserve-existing-output')
    return plan_sha,result_sha,calls,source


@pytest.mark.skipif(__import__('sys').platform!='linux' or __import__('os').getuid()!=1000,
                    reason='The manufactured runtime follows the registered Linux ownership contract.')
@pytest.mark.parametrize('scenario',['success','source_false','source_binding','mutated_input','existing_output'])
def test_full_main_fakes_preserve_bindings_and_never_upgrade_a_failed_source(tmp_path,monkeypatch,scenario):
    plan_sha,result_sha,calls,source=manufactured_main_project(tmp_path,monkeypatch,scenario)
    if scenario in ('source_binding','mutated_input','existing_output'):
        with pytest.raises(ValueError):reviewer.main(plan_sha,result_sha)
        if scenario=='existing_output':assert (tmp_path/reviewer.OUTPUT).read_bytes()==b'preserve-existing-output'
        else:assert not (tmp_path/reviewer.OUTPUT).exists()
        if scenario=='source_binding':assert not any(k=='replay' for k,_ in calls)
    else:
        reviewer.main(plan_sha,result_sha);report=reviewer.read(reviewer.OUTPUT)
        assert report['passed'] is True and report['source_stage_passed'] is (scenario=='success')
        assert report['preservation_only'] is (scenario=='source_false')
        assert report['new_solver_calls']==0 and report['lossless_JSON_integer_parameter_names']==['manufactured']
        assert calls.count(('packages',True))==2 and calls.count(('monitor',source['passed']))==2
        assert calls.count(('replay',True))==1
    assert reviewer.read(reviewer.RESULT)==source


def test_full_generated_npz_to_source_report_replay_keeps_json_integer_comparison_lossless():
    import copy,hashlib
    arrays,records,model,_,helpers=full_replay_fixture();reference,bindings,currencies,evidence=recipe_fixture()
    model={**model,'parameters':{'manufactured':2.0},'expressions':None}
    recipe=reviewer.expected_recipe(reference,bindings,currencies,evidence,reviewer.CHAIN,helpers)
    names=(*model['state_names'],'PPi_accounting');volume=1.0
    shared=reviewer.shared_recipe_document(recipe,names,volume);shared_sha=hashlib.sha256(reviewer.encoded(shared)).hexdigest()
    times=[float(i*60) for i in range(10)];births=[[0.0]*10 for _ in range(4)]
    selected={'times':times,'births':births,'intervals':reviewer.source_intervals(times,births),
              'raw_identity':{'bytes':1,'sha256':'0'*64}}
    driver=reviewer.source_driver_document(selected);receipts={}
    initial={**model['initial'],'PPi_accounting':0.0}
    for row in reviewer.segment_layout():
        if row['kind']!='demand':continue
        context={'accuracy':row['accuracy'],'case':row['source_case'],'placement':row['placement'],
                 'interval':row['interval'],'shared_recipe_sha256':shared_sha}
        _,document=reviewer.expected_receipt(recipe,initial,Fraction(),Fraction(1),context,chain_id=reviewer.CHAIN)
        receipts[row['label']]=document;b=reviewer.encoded(document)
        arrays[row['label']+'_jump_receipt_json']=helpers['read_npy'](typed_npy((len(b),),'|u1',b),True)
    for name,document in [('shared_recipe_json',shared),('source_driver_json',driver)]:
        b=reviewer.encoded(document);arrays[name]=helpers['read_npy'](typed_npy((len(b),),'|u1',b),True)
    raw=npz_fixture([(n,typed_npy(v['shape'],v['dtype'],v['body'])) for n,v in arrays.items()])
    zero={n:0.0 for n in model['rate_names']}
    functions={'binary_rates':lambda *_:dict(zero),'exact_rates':lambda *_:{n:Fraction() for n in zero}}
    assessment={'passed':True,'returned_records':1336,'solves':164,'jumps':144,
        'maximum_scaled_errors':dict.fromkeys(('states','rates','cofactor_pools','formal_phosphate'),0.0),
        'source_precision_is_separate_from_metabolic_precision':True,
        'source_precision_pairs':[['no_EGF','no_EGF_tight'],['EGF_1nM','EGF_1nM_tight']],
        'timing_scenarios_are_bounds':False,'unseen_within_interval_history_reconstructed':False,
        'all_returned_states_nonnegative':True,'all_jumps_exact_common_extent':True,
        'full_requested_pulse_applied':True,'limited_jumps':0,'steady_state_claimed':False,
        'physiological_prediction_supported':False,'boundary_or_gross_availability_proven':False,
        'ATP_final_minus_matched_zero_M':{f'{a}_{c}_{p}':0.0 for a in reviewer.ACCURACIES
                                        for c in reviewer.SOURCE_CASES for p in ('begin','end')}}
    facts={'raw':{'path':reviewer.SOURCE_RAW,**selected['raw_identity']},'selected_values':40,
        'event':'DUSP6_protein','event_column_zero_based':3,'no_extra_volume_or_nM_conversion':True,
        'source_driver_sha256':hashlib.sha256(reviewer.encoded(driver)).hexdigest(),'reference':recipe['reference'],
        'recipe_sha256':hashlib.sha256(reviewer.encoded(recipe)).hexdigest(),'native_chargers_checked':20,
        'target_volume_binary64_hex':volume.hex(),'source_amounts_are_not_physically_calibrated':True}
    source={'passed':True,'failure':None,'all_input_pins_unchanged_after':True,'source_raw_unchanged_after':True,
        'nominal_parameters':{'manufactured':2},'segments':records,'jumps':list(receipts),
        'assessment':assessment,'full_requested_pulse_applied':True,'limited_jumps':0,'source_facts':facts,
        'jump_receipts_sha256':hashlib.sha256(reviewer.encoded([[n,hashlib.sha256(reviewer.encoded(d)).hexdigest()]
                                                             for n,d in sorted(receipts.items())])).hexdigest()}
    before=copy.deepcopy(source)
    audit,got,roundoff=reviewer.replay_saved(source,raw,model,functions,reference,bindings,currencies,evidence,selected,volume,helpers)
    assert audit['complete'] is audit['numerical_criteria_passed'] is True and len(got)==144 and roundoff==0
    assert source==before and type(source['nominal_parameters']['manufactured']) is int
    changed=copy.deepcopy(source);changed['nominal_parameters']['manufactured']=3
    with pytest.raises(ValueError,match='NOMINAL_PARAMETER_BITS'):
        reviewer.replay_saved(changed,raw,model,functions,reference,bindings,currencies,evidence,selected,volume,helpers)


def test_registered_symmetric_max_magnitude_scale_at_a_near_boundary():
    coarse,fine=1.00001000015,1.0;absolute,relative=1e-10,1e-5
    expected=abs(coarse-fine)/(absolute+relative*max(abs(coarse),abs(fine)))
    fine_only=abs(coarse-fine)/(absolute+relative*abs(fine))
    assert expected<1<fine_only
    assert reviewer.scaled_difference([coarse],[fine],absolute,relative)==expected
    assert reviewer.scaled_difference([fine],[coarse],absolute,relative)==expected
