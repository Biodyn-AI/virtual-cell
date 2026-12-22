"""Local zero-pool diagnostics, not a global positivity proof or an ODE solver."""
import math

from vhcell.rbc_numerics import concentration_rhs, replay_rates


def audit_initial_boundary_faces(model):
    """Set each dynamic coordinate to zero, retaining every other source initial.

    A negative derivative is a numerical outward-pointing counterexample at
    that boundary point. No failing pool is clipped or assigned replacement
    kinetics. Absence of a counterexample here cannot prove global positivity.
    """
    initials={sid:spec['initial'] for sid,spec in model['species'].items()}
    outward=[];undefined=[]
    for sid in model['dynamic']:
        point=dict(initials);point[sid]=0.
        try:
            rates,activity=replay_rates(model,point)
            derivative,gross=concentration_rhs(model,rates,activity,[sid])
        except (ValueError,ZeroDivisionError,OverflowError) as error:
            undefined.append({'zero_species':sid,'error':type(error).__name__+': '+str(error)})
            continue
        value=float(derivative[0]);scale=1e-12+1e-10*float(gross[0])
        if not math.isfinite(value):raise ValueError('Finite boundary derivative required')
        if value<0:
            contributions={rid:float(model['stoichiometry'][rid].get(sid,0)*rate/model['species'][sid]['volume'])
                for rid,rate in zip(model['reactions'],rates) if model['stoichiometry'][rid].get(sid,0)*rate}
            outward.append({'zero_species':sid,'derivative':value,'gross_activity':float(gross[0]),
                'negative_margin_exceeds_replay_scale':-value>scale,'replay_scale':scale,
                'rate_contributions':contributions})
    return {'faces_checked':len(model['dynamic']),'outward_cases':outward,'undefined_cases':undefined,
        'other_coordinates':'Unchanged source initials; fixed species never depleted.',
        'global_positivity_proven':False,'ODE_calls':0,'source_kinetics_changed':False}
