"""Independent sealed UPR V2 expression replay and numerical assessment.

Only the independent ElementTree interpreter is imported. Native model,
RoadRunner, production assessment and solver entry points are never called.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from vhcell.upr_mathml_replay import SBMLExpressions

PLAN=ROOT/'models/upr_engineering_v2.json'
JOB=ROOT/'runs/upr_engineering_v2'
OUT=ROOT/'results/upr_saved_review_v2.json'
SOURCE_SHA='c9b1295dd0b9d34494cf471d06ad61607ccab87e950db67a21f64833eff64b31'
REPLAY_ATOL=1e-10
REPLAY_RTOL=1e-9


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text())


def literal_domains(values,profile):
    """Independent arithmetic on the recorded, unmodified operand values."""
    names=profile['species']+profile['assignments'];p=profile['parameters']
    q=dict(zip(names,values[:,:38].T));free=('UFP','BiP','IRE1','PERK','ATF6','BCL2','BH3','BAXm')
    st=q['mXbp1u'];et=.5*p['n']*q['IRE1A']
    v=p['kphos']*.5*p['n']*q['PERKA'];u=p['kdephos']*(q['GADD34']+p['CReP'])
    j=p['J']/p['eIF2aT'];k=p['K']/p['eIF2aT']
    strict={**{n:q[n] for n in free},'EMM_St':st,'EMM_Et':et,'fGK_v':v,'fGK_u':u}
    assert all(np.isfinite(a).all() and np.all(a>=0) for a in strict.values())
    emm=(st+et+p['krcSplice'])**2-4*st*et
    gamma=(v-u)+v*j+u*k;radical=gamma**2-4*(v-u)*u*k
    active=(v!=0)|(u!=0)
    assert np.all(emm>=0) and np.all(radical[active]>=0)
    denominators={
        'eIF2aT':np.array([p['eIF2aT']]),'kATF4':np.array([p['kATF4']]),
        'PERK_deactivation':1+p['extPERK']*q['UFP'],
        'WFS1':p['krcWFS']+q['ATF6p50'],
        'XBP1':p['krcXU']+p['basalXBP']+p['kmAtfsXBP']*q['ATF6p50'],
        'BiP':p['krcBiP']+p['basalBiP']+p['kmXbp']*q['Xbp1s']+p['kmAtfsBiP']*q['ATF6p50'],
        'ATF4':1+(q['eIF2a']/p['kATF4'])**p['nh'],
        'CHOP':p['krcCHOP']+p['kmAtff']*q['ATF4']+p['kmAtfs']*q['ATF6p50'],
        'GADD34':p['krcGADD34']+p['kmChop']*q['CHOP'],
        'BCL2':1+p['kmbc']*q['CHOP'],
        'fGK_active':gamma[active]+np.sqrt(radical[active])}
    assert all(np.isfinite(a).all() and np.all(a>0) for a in denominators.values())
    fraction=q['eIF2a']/p['eIF2aT'];floor=1e-9
    assert values[:,:27].min()>=-floor and values[:,38:].min()>=-floor
    assert np.all(fraction>=-floor) and np.all(fraction<=1+floor)
    return {'strict_minima':{n:float(a.min()) for n,a in strict.items()},
        'minimum_active_denominator':min(float(a.min()) for a in denominators.values() if a.size),
        'active_fraction_range':[float(fraction.min()),float(fraction.max())],
        'exact_nonnegative_states':bool(np.all(values[:,:27]>=0)),
        'exact_nonnegative_rates':bool(np.all(values[:,38:]>=0))}


def compare(a,b,profile,criteria):
    offset=0;report={}
    for kind,names in [('state',profile['species']),('assignment',profile['assignments']),('rate',profile['reactions'])]:
        x=a[:,offset:offset+len(names)];y=b[:,offset:offset+len(names)]
        error=abs(x-y)/(criteria[kind+'_atol']+criteria[kind+'_rtol']*np.maximum(abs(x),abs(y)))
        row,col=np.unravel_index(error.argmax(),error.shape)
        report[kind]={'maximum_normalized_error':float(error.max()),'worst_time_index':int(row),
            'worst_id':names[col],'passed':bool(error.max()<=1)}
        offset+=len(names)
    return report


def main(protocol_sha,summary_sha,exit_sha):
    summary_path=JOB/'summary.json';exit_path=JOB/'exit.json';launch_path=JOB/'launch_record.json'
    seals={PLAN:protocol_sha,summary_path:summary_sha,exit_path:exit_sha}
    for path,value in seals.items():assert sha(path)==value
    plan=read(PLAN);summary=read(summary_path);ended=read(exit_path);launch=read(launch_path)
    assert plan['status']=='FROZEN' and plan['schema']=='upr_engineering_plan_v2'
    assert plan['profile']['source_sha256']==SOURCE_SHA
    assert summary['protocol_sha256']==ended['protocol_sha256']==launch['protocol_sha256']==protocol_sha
    assert ended['launch_sha256']==sha(launch_path) and ended['owned_descendants_remaining_at_exit']==[]
    assert ended['launcher_sha256']==launch['launcher_sha256']==plan['input_sha256']['scripts/launch_upr_engineering_v2.py']
    assert launch['limits']==plan['limits']
    assert summary['all_pins_unchanged_after'] is True
    # A failed worker is rejected before the launcher sets its success-only
    # postcheck fields. All actual input bytes are independently checked below.
    if summary['passed']:
        assert ended['summary_sha256']==summary_sha and ended['all_pins_unchanged_after'] is True
    assert launch['core_limits']==ended['core_limits']==[0,0]
    pins=dict(plan['input_sha256'])
    for name,value in launch['approval_sha256'].items():
        assert read(ROOT/name)['passed'] is True;pins[name]=value
    for name,value in pins.items():assert sha(Path(name) if Path(name).is_absolute() else ROOT/name)==value
    source=next(Path(n) for n,h in plan['input_sha256'].items() if h==SOURCE_SHA)
    expressions=SBMLExpressions(source.read_bytes());profile=plan['profile']
    assert expressions.species==profile['species'] and expressions.assignment_order==profile['assignments']
    assert expressions.reaction_order==profile['reactions']
    assert expressions.constants==profile['parameters']|profile['compartments']
    journal=Path(plan['private_journal']);metadata=read(journal/'metadata.json')
    columns=['time']+expressions.species+expressions.assignment_order+expressions.reaction_order
    assert metadata['protocol_sha256']==protocol_sha and metadata['source_sha256']==SOURCE_SHA
    assert metadata['schema']=='upr_full_journal_v2'
    assert metadata['columns']==columns and metadata['grid']==plan['grid']
    assert metadata['runs']==[case['name']+'_'+tol for case in plan['cases'] for tol in ('standard','tight')]
    files=summary['journal']['files'];assert set(files)=={p.name for p in journal.iterdir()}
    assert not journal.is_symlink() and journal.stat().st_uid==os.getuid()==1000 and journal.stat().st_mode&0o777==0o700
    logical=journal.stat().st_size;allocated=journal.stat().st_blocks*512
    for name,facts in files.items():
        path=journal/name;st=path.lstat()
        assert not path.is_symlink() and path.is_file() and st.st_uid==1000 and st.st_mode&0o777==0o600
        assert st.st_size==facts['bytes'] and sha(path)==facts['sha256']
        logical+=st.st_size;allocated+=st.st_blocks*512
    assert (logical,allocated)==(summary['journal']['logical_bytes'],summary['journal']['allocated_bytes'])
    assert max(logical,allocated)<=1048576
    returned=set(summary['observed_returns']);assert set(files)=={'metadata.json',*(n+'.npy' for n in returned)}
    assert set(summary['completed_runs'])<=returned<=set(metadata['runs'])
    arrays={};domains={};replayed=0;maximum=0.;exact=True
    for case in plan['cases']:
        for tolerance in ('standard','tight'):
            name=case['name']+'_'+tolerance
            if name not in returned:continue
            raw=np.load(journal/(name+'.npy'),allow_pickle=False)
            assert raw.shape==(101,101) and raw.dtype==np.dtype('<f8') and np.isfinite(raw).all()
            assert np.array_equal(raw[:,0].view('u8'),np.asarray(plan['grid'],dtype='<f8').view('u8'))
            values=raw[:,1:];assert np.array_equal(values[0,:27],np.zeros(27))
            assert summary['observed_returns'][name]['sha256']==files[name+'.npy']['sha256']
            arrays[name]=values;domains[name]=literal_domains(values,profile)
            for row in values:
                assignments,rates=expressions.evaluate(dict(zip(expressions.species,map(float,row[:27]))),
                    overrides={'extATT':case['extATT'],'switch':case['switch']})
                expected=np.array([assignments[n] for n in profile['assignments']]+[rates[n] for n in profile['reactions']])
                observed=row[27:];error=abs(observed-expected)/(REPLAY_ATOL+REPLAY_RTOL*np.maximum(abs(observed),abs(expected)))
                assert np.isfinite(error).all() and error.max()<=1
                exact=exact and bool(np.array_equal(observed,expected));maximum=max(maximum,float(error.max()));replayed+=len(expected)
    convergence={}
    for case in plan['cases']:
        names=[case['name']+'_'+t for t in ('standard','tight')]
        if not all(n in arrays for n in names):continue
        independent=compare(*(arrays[n] for n in names),profile,plan['criteria']);convergence[case['name']]=independent
        for kind,record in independent.items():assert record==summary['convergence'][case['name']]['groups'][kind]
    cancellation=None
    if {'extATT0_switch0_standard','extATT0_switch0_tight'}<=set(arrays):
        a,b=[arrays['extATT0_switch0_'+t] for t in ('standard','tight')]
        ids=profile['species']+profile['assignments']+profile['reactions']
        row=convergence['extATT0_switch0']['assignment']['worst_time_index']
        x,y=a[row],b[row];i,j,f=[ids.index(n) for n in ('BAXmT','BAXmBCL2','BAXm')]
        assert x[f]==x[i]-x[j] and y[f]==y[i]-y[j]
        cancellation={'time':plan['grid'][row],
            'standard':{n:float(x[ids.index(n)]) for n in ('BAXmT','BAXmBCL2','BAXm','BCL2','rea11')},
            'tight':{n:float(y[ids.index(n)]) for n in ('BAXmT','BAXmBCL2','BAXm','BCL2','rea11')},
            'component_pair_differences':{'BAXmT':float(x[i]-y[i]),'BAXmBCL2':float(x[j]-y[j])},
            'free_difference':float(x[f]-y[f]),
            'cancellation_amplification_tight':float((abs(y[i])+abs(y[j]))/abs(y[f])),
            'interpretation':'Small component discrepancies combine in the free-pool subtraction and its binding rate. BAXT is an open constant source, not an upper bound for these inventories.'}
    conditioning=None
    if {'extATT1_switch0_standard','extATT1_switch0_tight'}<=set(arrays):
        p=profile['parameters'];ids=profile['species']+profile['assignments']+profile['reactions']
        row=convergence['extATT1_switch0']['assignment']['worst_time_index']
        points={}
        for tolerance in ('standard','tight'):
            x=arrays['extATT1_switch0_'+tolerance][row]
            perka=x[ids.index('PERKA')];gadd=x[ids.index('GADD34')]
            v=p['kphos']*.5*p['n']*perka;u=p['kdephos']*(gadd+p['CReP'])
            j=p['J']/p['eIF2aT'];k=p['K']/p['eIF2aT']
            gamma=(v-u)+v*j+u*k;rad=gamma**2-4*(v-u)*u*k
            root=math.sqrt(rad);den=gamma+root;num=2*u*k
            assert root>0 and den>0
            # Analytic local sensitivity of the same literal quotient, evaluated
            # only on sealed saved points; no replacement or stabilized law.
            dv=1+j+(2*gamma*(1+j)-4*u*k)/(2*root)
            du=-1+k+(2*gamma*(-1+k)-4*(v-2*u)*k)/(2*root)
            fv=-num*dv/den**2;fu=2*k/den-num*du/den**2
            points[tolerance]={'PERKA':float(perka),'GADD34':float(gadd),'v':float(v),'u':float(u),
                'Gamma':float(gamma),'radicand':float(rad),'sqrt':float(root),'denominator':float(den),
                'denominator_cancellation_factor':float((abs(gamma)+abs(root))/abs(den)),
                'eIF2a':float(x[ids.index('eIF2a')]),'re23':float(x[ids.index('re23')]),
                'local_d_eIF2a_d_v':float(p['eIF2aT']*fv),'local_d_eIF2a_d_u':float(p['eIF2aT']*fu)}
        a,b=points['standard'],points['tight']
        conditioning={'time':plan['grid'][row],'points':points,
            'standard_minus_tight':{n:a[n]-b[n] for n in ('PERKA','GADD34','v','u','eIF2a','re23')},
            'tight_linearized_eIF2a_difference':b['local_d_eIF2a_d_v']*(a['v']-b['v'])+b['local_d_eIF2a_d_u']*(a['u']-b['u']),
            'interpretation':'Literal fGK quotient sensitivity at the saved point; a local diagnostic, not a uniform error bound or a source-law replacement. re23 depends on eIF2a through1/(1+(eIF2a/kATF4)^nh). All recorded domains remain independently checked.'}
    expected_pass=(len(arrays)==8 and all(v['passed'] for groups in convergence.values() for v in groups.values()))
    assert expected_pass is summary['passed'] and summary['passed'] is ended['passed']
    for name,facts in files.items():assert sha(journal/name)==facts['sha256']
    for name,value in pins.items():assert sha(Path(name) if Path(name).is_absolute() else ROOT/name)==value
    for path,value in seals.items():assert sha(path)==value
    report={'schema':'upr_independent_saved_review_v2','passed':bool(summary['passed']),
        'diagnostic_passed':True,'replay_passed':True,'native_run_passed':bool(summary['passed']),'protocol_sha256':protocol_sha,'summary_sha256':summary_sha,'exit_sha256':exit_sha,
        'producer_sha256':sha(Path(__file__)),'interpreter_sha256':sha(ROOT/'src/vhcell/upr_mathml_replay.py'),
        'source_sha256':SOURCE_SHA,'input_and_approval_pins':len(pins),'returned_runs':list(arrays),
        'unattempted_runs':[n for n in metadata['runs'] if n not in arrays],
        'source_assignment_and_rate_values_replayed':replayed,'all_replayed_values_exactly_equal':exact,
        'maximum_algebra_normalized_error':maximum,'replay_tolerance':[REPLAY_ATOL,REPLAY_RTOL],
        'independent_convergence':convergence,'recorded_domains':domains,'cancellation':cancellation,'fGK_conditioning':conditioning,
        'journal_logical_bytes_including_directory':logical,'journal_allocated_bytes_including_directory':allocated,
        'scope':'Saved source-coordinate arrays and independent lexical MathML only. Original native verdict is retained, including any convergence failure; no RR/native/kernel/RHS/solver calls, physical calibration, continuous invariance, MCF10A/currency coupling or experimental validation.'}
    with OUT.open('x') as stream:json.dump(report,stream,separators=(',',':'),allow_nan=False);stream.write('\n')
    print(json.dumps({'passed':report['passed'],'diagnostic_passed':True,'receipt_sha256':sha(OUT),'bytes':OUT.stat().st_size}))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--protocol-sha256',required=True);parser.add_argument('--summary-sha256',required=True);parser.add_argument('--exit-sha256',required=True)
    args=parser.parse_args();main(args.protocol_sha256,args.summary_sha256,args.exit_sha256)
