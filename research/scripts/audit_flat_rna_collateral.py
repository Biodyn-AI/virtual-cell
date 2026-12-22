"""Replay previously regulated RNA reporters in two already-scored external assays."""
import argparse
from hashlib import sha256
import math
from pathlib import Path
from statistics import mean

from fit_erk_rna_response import background, forecast
from native_rna_coverage import RESULTS, read, write
from vhcell.broad_rna_promoters import PANEL
from vhcell.e2f_cycle_promoters import TARGETS
from vhcell.rna_regulation_profiles import build_research_profile

PARENT = 'mixed_cycle_24_forecast.json.gz'
PINS = {PARENT:'c591aca2dc1d7d866d7387732948a2e2c7fe55935880d0e625112cd3b6441bd8',
        'broad_rna_gse254479_score.json.gz':'edf4dc3307b37b701743b0dff7eef0c15841e0e448b8835e889e673693f0055a',
        'e2f_cycle_gse254479_score.json.gz':'bd32b9a994b12575b59ccea9809cc0d6337ae66f20da52fb2484776a46a8c591',
        'broad_rna_gse24391_score.json.gz':'4179b878c979ed2ed12d649fc8da3f6b0c7d5f64e5f4e4e49c80de71e1313ff9',
        'e2f_cycle_gse24391_score.json.gz':'cbf42f1082155d3b62023afc259401e063bc8c593393642703f0241465c0d702'}
ARMS = ['flat90','flat90-full','flat90-transient','flat90-erk-attenuated']


def panel_statistics(genes,minutes,all_minutes,models,observed):
    indices = [all_minutes.index(t) for t in minutes[1:]]
    eligible = sorted(g for g in genes if observed[g] is not None and all(v is not None for v in observed[g]))
    errors = {a:{g:mean(abs(math.log2(rows[g]['rna_fold'][j])-v) for j,v in zip(indices,observed[g][1:]))
              for g in eligible} for a,rows in models.items()}
    errors['no_change'] = {g:mean(map(abs,observed[g][1:])) for g in eligible}
    return dict(genes=eligible,excluded=sorted(set(genes)-set(eligible)),per_gene_absolute_error=errors,
                mae={a:mean(values.values()) for a,values in errors.items()})


def run(arm,work):
    for name,digest in PINS.items():
        if sha256((RESULTS/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('Previously scored RNA evidence differs for '+name)
    parent = read(RESULTS/PARENT)
    clock = parent['rna_minutes']
    panels = {'previous_20':sorted(PANEL),'previous_4':sorted(TARGETS),'all_previous':sorted(set(PANEL)|set(TARGETS))}
    if arm in ARMS:
        sbml,_ = build_research_profile(background(),arm,RESULTS)
        write(work/('collateral_'+arm+'.json.gz'),forecast(sbml,panels['all_previous'],'old_panels',protocol=(48,3.12,clock)))
        return
    models = {'mixed-cycle':parent['models']['mixed_cycle']}
    precisions = {'mixed-cycle':parent['all_state_precision']}
    for a in ARMS:
        report = read(work/('collateral_'+a+'.json.gz'))
        models[a] = report['models']['erk_gene_gain']
        precisions[a] = report['all_state_precision']
    cohorts = {}
    for series,minutes in parent['cohort_grids'].items():
        observed = {}
        for source in ('broad_rna','e2f_cycle'):
            archive = read(RESULTS/(source+'_'+series.lower()+'_score.json.gz'))
            observed.update({g:r.get('observed_log2') for g,r in archive['genes'].items()})
        if set(observed)!=set(panels['all_previous']):
            raise ValueError('Old panel coverage mismatch')
        windows = {'complete':minutes}
        if series=='GSE254479':
            windows['before_DMSO_9h'] = minutes[:2]
        cohorts[series] = {}
        for label,window in windows.items():
            used = {g:[row[minutes.index(t)] for t in window] if row is not None else None for g,row in observed.items()}
            cohorts[series][label] = {name:panel_statistics(gs,window,clock,models,used) for name,gs in panels.items()}
    write(RESULTS/'flat90_prior_rna_collateral.json.gz',dict(status='exploratory replay of existing measurements',
          sources_sha256=PINS,full_state_precision=precisions,minutes=clock,models=models,cohorts=cohorts))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('arm',choices=[*ARMS,'summarize'])
    p.add_argument('--work',required=True,type=Path)
    args=p.parse_args()
    run(args.arm,args.work)
