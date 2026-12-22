"""Determine the late CDKN1B RNA birth requirement under native RNA clearance."""
from itertools import product
from math import isclose,log2
from statistics import mean

from forecast_cdkn1b_akt import DOSES
from score_cdkn1b_mk2206_wells import SCORE,forecast_path
from score_flat90_transfer import RESULTS,read_json,require,save,sha


def late_input_ratio(early_fold,late_fold,early_vehicle,late_vehicle,surviving):
    """Ratio of exponentially weighted total drug/vehicle RNA production over an interval."""
    require(min(early_fold,late_fold,early_vehicle,late_vehicle)>0 and 0<=surviving<1,'Invalid abundance or survival')
    vehicle_input=late_vehicle-surviving*early_vehicle
    require(vehicle_input>0,'No positive late vehicle input')
    return (late_fold*late_vehicle-surviving*early_fold*early_vehicle)/vehicle_input


def audit():
    source=RESULTS/'flat90_turnover_bound_diagnostic.json.gz'
    require(sha(source)=='8db6b7928ccf36e6c6209c99feb133c40d07dde809fdf84e9286a71860cdc6c3','Changed native RNA kinetics')
    half=read_json(source)['half_life_minutes']['CDKN1B']
    require(isclose(half,128.93362733629937,rel_tol=1e-12),'Unrecognized native CDKN1B decay')
    surviving=2**(-(24-3)*60/half)
    native,candidate=[read_json(forecast_path(v,'tight')) for v in ('native','candidate')]
    mk=read_json(SCORE);al=read_json(RESULTS/'alpelisib_broad_held_score.json.gz')
    measured={'MK2206':mk['plate_contrasts'],'alpelisib':al['physical_plate_contrasts']['CDKN1B']['alpelisib']}
    outputs={}
    for study,wells in measured.items():
        rows={}
        for dose in DOSES:
            d=str(dose);early,late=wells['3:'+d],wells['24:'+d]
            historical='Broad_'+d
            vehicle0=native['historical'][historical]['vehicle_nM'][1:]
            vehicle1=candidate['historical'][historical]['vehicle_nM'][1:]
            if study=='MK2206':
                curves=[arm['forecasts']['calibrated'][d][1:] for arm in (native,candidate)]
            else:
                curves=[arm['historical'][historical]['log2'][1:] for arm in (native,candidate)]
            observed=[early['observed'],late['observed']]
            inputs={k:late_input_ratio(2**observed[0],2**observed[1],*ctrl,surviving)
                    for k,ctrl in [('native_vehicle',vehicle0),('candidate_vehicle',vehicle1),('constant_vehicle',[1.,1.])]}
            cross=[late_input_ratio(2**a,2**b,*vehicle0,surviving) for a,b in product(early['plates'].values(),late['plates'].values())]
            predicted_inputs={k:late_input_ratio(2**curve[0],2**curve[1],*ctrl,surviving)
                              for k,curve,ctrl in [('native',curves[0],vehicle0),('candidate',curves[1],vehicle1)]}
            # After 3h resume the native birth and clearance histories in both arms.
            # Only the extra stocks present at the switch survive with the native half-life.
            vehicle_at_24h=vehicle0[1]+surviving*(vehicle1[0]-vehicle0[0])
            treated_at_24h=vehicle0[1]*2**curves[0][1]+surviving*(vehicle1[0]*2**curves[1][0]-vehicle0[0]*2**curves[0][0])
            pulse=[curves[1][0],log2(treated_at_24h/vehicle_at_24h)]
            rows[d]=dict(observed=observed,required_late_input_ratios=inputs,all_plate_cross_range=[min(cross),max(cross)],
                         model_late_input_ratios=predicted_inputs,constant=[0.,0.],native=curves[0],candidate=curves[1],
                         three_hour_pulse=pulse)
        scores={arm:{clock:mean(abs(row[arm][i]-row['observed'][i]) for row in rows.values())
                     for i,clock in enumerate(('3h','24h'))} for arm in ('constant','native','candidate','three_hour_pulse')}
        outputs[study]=dict(doses=rows,mae=scores)
    return dict(half_minutes=half,surviving_3h_to_24h=surviving,studies=outputs,
                source_sha256={p.name:sha(p) for p in (source,SCORE,RESULTS/'alpelisib_broad_held_score.json.gz',
                                                       forecast_path('native','tight'),forecast_path('candidate','tight'))})


if __name__=='__main__':
    save(RESULTS/'cdkn1b_late_production_bounds.json.gz',audit())
