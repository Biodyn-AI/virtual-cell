"""Pure checks of saved literal AMPK coordinates; no model/solver evaluation.

Matrices are species/flux-major. Basal records contain only a terminal point;
stress records contain the registered68 samples. All raw values are retained.
"""
import math

STATES = ['AMP','ADP','ATP','PCr','Ca','CaM','CaCaM','CaMKK','CaMKK_act',
          'AMPK','pAMPK','AMP_AMPK','ADP_AMPK','ATP_AMPK','AMP_pAMPK',
          'ADP_pAMPK','ATP_pAMPK','AMPKAR','pAMPKAR']
FLUXES = [f'J{i}' for i in range(1,22)] + ['JCa','JCaMKK_act',
          'JCaMKK_dephos','Jgly','Jhydro','JAK','Joxphos','JCK']
TIMES = [0.,.001,.01,.1,.5,1.,2.,5.] + [float(i) for i in range(10,601,10)]
KINDS = ['signed','positive','negative']


def _vector(values, size, label):
    if not isinstance(values,(list,tuple)) or len(values)!=size:
        raise ValueError(label+': wrong vector shape')
    if any(type(v) not in (int,float) or not math.isfinite(v) for v in values):
        raise ValueError(label+': finite real numeric values required')
    return tuple(float(v) for v in values)


def _matrix(values, rows, label):
    if not isinstance(values,(list,tuple)) or len(values)!=rows:
        raise ValueError(label+': wrong matrix orientation/shape')
    return tuple(_vector(row,68,label) for row in values)


def _sum(values):
    try:
        result=math.fsum(values)
    except (OverflowError,ValueError) as error:
        raise ValueError('Nonfinite derived arithmetic') from error
    if not math.isfinite(result):raise ValueError('Nonfinite derived arithmetic')
    return result


def _scaled(delta, gross, atol, rtol):
    if not math.isfinite(delta) or not math.isfinite(gross) or gross<0:
        raise ValueError('Nonfinite derived arithmetic')
    return abs(delta)/(atol+rtol*gross)


def _profile(profile):
    if profile['state_order']!=STATES or profile['flux_order']!=FLUXES:
        raise ValueError('Exact19-state/29-flux source order required')
    if list(profile['initials'])!=STATES:
        raise ValueError('Ordered source initials required')
    initial=_vector(list(profile['initials'].values()),19,'initials')
    if (_vector(profile['stress_times'],68,'stress_times')!=tuple(TIMES)
            or profile['calcium_state_index']!=4
            or _vector(profile['calcium_reset_singleton'],1,'calcium_reset')!=(.25,)
            or type(profile['TCr']) not in (int,float) or profile['TCr']!=39.):
        raise ValueError('Exact registered time/reset/creatine contract required')
    derivatives=profile['derivative_coefficients'];pools=profile['pools']
    if set(derivatives)!=set(STATES) or len(pools)!=6:
        raise ValueError('Complete derivative rows and six inventories required')
    for row in derivatives.values():
        if any(j not in FLUXES or type(c) is not int for j,c in row.items()):
            raise ValueError('Exact integer source derivative coefficients required')
    for weights in pools.values():
        if not weights or any(s not in STATES or type(w) is not int or w<=0 for s,w in weights.items()):
            raise ValueError('Positive integer inventory weights required')
        for flux in FLUXES:
            if sum(w*derivatives[s].get(flux,0) for s,w in weights.items()):
                raise ValueError('Declared inventory does not annihilate source flux columns')
    return initial


def _record(record):
    result={key:_vector(record[key],19,key) for key in ['basal','basal_rhs']}
    result.update({key:_matrix(record[key],19,key) for key in ['stress','stress_rhs']})
    for field in ['basal_flux','stress_flux']:
        if set(record[field])!=set(KINDS):raise ValueError('All three flux observations required')
        result[field]={kind:(_vector(record[field][kind],29,field) if field=='basal_flux'
                            else _matrix(record[field][kind],29,field)) for kind in KINDS}
    return result


def _run(profile, record, initial):
    basal=record['basal'];stress=record['stress'];derivatives=profile['derivative_coefficients']
    stress_points=[tuple(row[t] for row in stress) for t in range(68)]
    all_states=[initial,basal,*stress_points]
    reset=list(basal);reset[4]=.25
    # Equality binds the actual sampled t=0 to the source shallow-copy reset.
    reset_equal=stress_points[0]==tuple(reset)
    minima=min(v for point in all_states for v in point)
    ADP_min=min(point[1] for point in all_states)
    PCr_min=min(point[3] for point in all_states);PCr_max=max(point[3] for point in all_states)
    net_max=rhs_max=net_abs=rhs_abs=0.;positive_min=negative_min=math.inf
    points=[(record['basal_rhs'],record['basal_flux'])]
    points += [(tuple(row[t] for row in record['stress_rhs']),
                {k:tuple(row[t] for row in record['stress_flux'][k]) for k in KINDS}) for t in range(68)]
    indices={name:i for i,name in enumerate(FLUXES)}
    for rhs,flux in points:
        signed,positive,negative=(flux[k] for k in KINDS)
        positive_min=min(positive_min,min(positive));negative_min=min(negative_min,min(negative))
        activity=[abs(p)+abs(n) for p,n in zip(positive,negative)]
        for j in range(29):
            error=signed[j]-(positive[j]-negative[j])
            net_max=max(net_max,_scaled(error,activity[j],1e-12,1e-10));net_abs=max(net_abs,abs(error))
        for i,state in enumerate(STATES):
            row=derivatives[state]
            expected=_sum(c*signed[indices[j]] for j,c in row.items())
            gross=_sum(abs(c)*activity[indices[j]] for j,c in row.items())
            error=rhs[i]-expected
            rhs_max=max(rhs_max,_scaled(error,gross,1e-12,1e-10));rhs_abs=max(rhs_abs,abs(error))
    pool_results={}
    for name,weights in profile['pools'].items():
        def total(point):return _sum(w*point[STATES.index(s)] for s,w in weights.items())
        origin=total(initial);terminal=total(basal);reset_total=total(reset)
        drift=abs(terminal-origin)
        stress_drift=max(abs(total(point)-reset_total) for point in stress_points)
        pool_results[name]={'initial':origin,'basal_terminal':terminal,'stress_origin':reset_total,
            'reset_jump':reset_total-terminal,'basal_abs_drift':drift,'stress_max_abs_drift':stress_drift,
            'basal_scaled_drift':drift/(1e-8+1e-7*abs(origin)),
            'stress_scaled_drift':stress_drift/(1e-8+1e-7*abs(reset_total))}
    floor=minima>=-1e-9;ADP_ok=ADP_min>=0;PCr_ok=PCr_min>=-1e-9 and PCr_max<=profile['TCr']+1e-9
    pool_max=max(max(p['basal_scaled_drift'],p['stress_scaled_drift']) for p in pool_results.values())
    return {'passed':floor and ADP_ok and PCr_ok and reset_equal and net_max<=1 and rhs_max<=1 and pool_max<=1,
        'state_minimum':minima,'ADP_minimum':ADP_min,'PCr_minimum':PCr_min,'PCr_maximum':PCr_max,
        'state_floor_passed':floor,'ADP_nonnegative':ADP_ok,'PCr_domain_passed':PCr_ok,
        'exact_nonnegative_state_domain':minima>=0 and PCr_max<=profile['TCr'],
        'reset_copy_equal':reset_equal,'positive_activity_minimum':positive_min,
        'negative_activity_minimum':negative_min,'directional_activities_nonnegative':min(positive_min,negative_min)>=0,
        'net_identity_max_scaled':net_max,'net_identity_max_abs':net_abs,
        'RHS_identity_max_scaled':rhs_max,'RHS_identity_max_abs':rhs_abs,'pool_max_scaled_drift':pool_max,
        'pools':pool_results}


def validate_reference(profile, standard, tight):
    """Return fixed-criterion diagnostics; malformed/nonfinite records reject.

    A False verdict preserves raw numerical violations. This checks only saved
    points and formal source-coordinate inventories, never physical units,
    continuous positivity, steady state, calibration or experimental agreement.
    """
    initial=_profile(profile);a=_record(standard);b=_record(tight)
    checks={label:_run(profile,record,initial) for label,record in [('standard',a),('tight',b)]}
    convergence={};state_abs=flux_abs=0.
    for phase in ['basal','stress']:
        states_a=a[phase] if phase=='basal' else [v for row in a[phase] for v in row]
        states_b=b[phase] if phase=='basal' else [v for row in b[phase] for v in row]
        state_errors=[_scaled(x-y,max(abs(x),abs(y)),1e-8,1e-5) for x,y in zip(states_a,states_b)]
        convergence['state_'+phase+'_max_scaled']=max(state_errors)
        state_abs=max(state_abs,max(abs(x-y) for x,y in zip(states_a,states_b)))
        fa,fb=a[phase+'_flux'],b[phase+'_flux']
        if phase=='stress':
            fa={k:[v for row in fa[k] for v in row] for k in KINDS}
            fb={k:[v for row in fb[k] for v in row] for k in KINDS}
        errors=[]
        for j,(x,y) in enumerate(zip(fa['signed'],fb['signed'])):
            gross=max(abs(fa['positive'][j])+abs(fa['negative'][j]),abs(fb['positive'][j])+abs(fb['negative'][j]))
            errors.append(_scaled(x-y,gross,1e-8,1e-5));flux_abs=max(flux_abs,abs(x-y))
        convergence['flux_'+phase+'_max_scaled']=max(errors)
    convergence.update({'state_max_abs_difference':state_abs,'flux_max_abs_difference':flux_abs})
    passed=all(c['passed'] for c in checks.values()) and all(v<=1 for k,v in convergence.items() if k.endswith('_max_scaled'))
    return {'passed':passed,**checks,'convergence':convergence,
        'criteria':{'state_convergence':[1e-8,1e-5],'flux_gross_convergence':[1e-8,1e-5],
                    'net_RHS_gross_identity':[1e-12,1e-10],'pool_drift':[1e-8,1e-7],
                    'state_floor':-1e-9,'ADP_minimum':0.,'PCr_upper_slack':1e-9},
        'scope':'Basal initial/terminal and68 stress samples only; formal coordinates, no clipping or physical unit assignment.'}
