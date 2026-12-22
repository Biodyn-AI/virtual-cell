"""Transfer frozen donor EMT slopes using four measured, non-target Houston marker RNAs."""
import argparse
from pathlib import Path
from statistics import mean

from forecast_lyon_emt_state import emt_coordinate
from score_flat90_transfer import RESULTS, ROOT, read_json, require, save, sha
from score_tgfb_houston_rna import IDENTITY, FORECASTS, observed_fold


def measured_state(markers,targets,changes,cap):
    require(not (markers.keys()&targets.keys()) and not (set(markers.values())&set(targets.values())),
            'Evaluation targets overlap the measured marker inputs')
    return min(cap,emt_coordinate(changes))


def score(root):
    require(sha(IDENTITY)==FORECASTS[IDENTITY], 'Changed pre-Houston EMT fit')
    fit=read_json(IDENTITY)
    whole=RESULTS/'tgfb_houston_rna_full.json.gz'
    full=read_json(whole)
    require('full_depth_plan_sha256' in full, 'Expected complete Houston sources')
    cultures={}
    for run,lib in full['libraries'].items():
        path=root/'full'/run/'quantification.json.gz'
        require(sha(path)==lib['quantification_sha256'], 'Changed whole-library counts')
        cultures[run]=read_json(path)
    outcomes={}
    for variant,comparison in full['outcomes'].items():
        unit,method_and_omission=variant.split('_',1)
        method,omitted=method_and_omission.rsplit('_',1)
        days={}
        for day,clock in comparison['days'].items():
            ref,treat=clock['control_run'],clock['treated_run']
            marker_changes={}
            for name,ensembl in fit['marker_ids'].items():
                counts=[cultures[a]['counts'][omitted][unit].get(ensembl,0) for a in (ref,treat)]
                change=observed_fold(*counts,comparison['scale'][ref],comparison['scale'][treat])
                require(change is not None,'Insufficient counts for registered marker')
                marker_changes[name]=change
            state=measured_state(fit['marker_ids'],fit['target_ids'],marker_changes,fit['maximum_state'])
            genes={}
            for gene,measurement in clock['observations'].items():
                native=full['forecasts'][day][gene]['native_weighted']
                prediction={'constant':0.,'native_weighted':native,'clock_EMT':fit['clock_predictions'][gene][int(day)-1],
                            'marker_conditioned':native+fit['slopes'][gene]*state,
                            'native_consensus':full['forecasts'][day][gene]['native_consensus']}
                genes[gene]=dict(measured=measurement['log2'],prediction=prediction)
            panels={}
            for group,registered in full['groups'].items():
                selected=sorted(set(registered)&genes.keys())
                panels[group]=dict(n=len(selected),mae={key:mean(abs(genes[g]['measured']-genes[g]['prediction'][key])
                                                                for g in selected)
                                                        for key in genes[selected[0]]['prediction']} if selected else {})
            days[day]=dict(marker_log2=marker_changes,emt_state=state,clock_state=fit['clock_state'][int(day)-1],
                           genes=genes,panels=panels)
        outcomes[variant]=dict(unit=unit,normalization=method,omitted_quarter=omitted,days=days)
    return dict(outcomes=outcomes,fit_sha256=sha(IDENTITY),full_score_sha256=sha(whole),
                plan_sha256=sha(ROOT/'docs/TGFB_HOUSTON_EMT_PLAN.md'))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source',type=Path)
    save(RESULTS/'tgfb_houston_emt_full.json.gz',score(cli.parse_args().source))
