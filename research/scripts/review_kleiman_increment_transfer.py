"""Compare modeled and observed phospho-signals after subtracting each pre-EGF baseline."""
from math import isclose,isfinite
from pathlib import Path
from statistics import mean

from score_flat90_transfer import RESULTS,read_json,require,save,sha

BLUE=RESULTS/'kleiman_untreated_signals.json'
RED=RESULTS/'kleiman_gefitinib_signals.json'
SCORES=RESULTS/'acute_egfr_erk_external_score.json.gz'


def increments(stimulation,intervention_index,measurement,modeled):
    clocks=stimulation['minutes_from_EGF']
    untreated=stimulation['ordinate']
    y=measurement['ordinate']
    require(len(y)==len(modeled)>1 and len(clocks)==len(untreated)>intervention_index>0
            and abs(clocks[0])<.2 and abs(clocks[intervention_index]-10)<.2
            and all(isfinite(v) for v in [*y,*untreated,*modeled]) and isclose(modeled[0],1.)
            and isclose(untreated[intervention_index],y[0]) and y[0]>untreated[0],
            'Incompatible readouts, baseline or shared drug start')
    # A post-inhibitor ordinate below the starved cell signal is a negative induced response.
    observed=[(signal-untreated[0])/(y[0]-untreated[0]) for signal in y]
    return dict(observed=observed,modeled=modeled,mae=mean(abs(a-b) for a,b in zip(observed[1:],modeled[1:])),
                constant_mae=mean(abs(x-1) for x in observed[1:]))


def review():
    blue,red,scores=map(read_json,[BLUE,RED,SCORES])
    require(sha(BLUE)=='8ae3393bf7e4bd92156321eb782f99abc332a43f3c7abdfeafcf404608be95f3'
            and sha(RED)==scores['assay_sha256']==blue['inhibitor_measurements_sha256'],'Baseline or assay changed')
    evaluations={}
    for case,channels in scores['scores'].items():
        evaluations[case]={}
        for marker,channel in [('pEGFR','EGFR_pY1173'),('ppERK','ERK_pT202_Y204')]:
            baseline=blue['assays'][channel]
            measurements=red['assays'][channel]['primary']
            evaluations[case][marker]={residual:increments(baseline['primary'],baseline['shared_intervention_index'],
                                       measurements,comparison['primary']['pre_EGF_subtracted'])
                                       for residual,comparison in channels[marker].items()}
    return dict(source_sha256={p.name:sha(p) for p in (BLUE,RED,SCORES)},reviewer_sha256=sha(Path(__file__)),
                comparisons=evaluations)


if __name__=='__main__':
    save(RESULTS/'acute_egfr_erk_increment_score.json.gz',review())
