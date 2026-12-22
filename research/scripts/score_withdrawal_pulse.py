"""Compare frozen sustained-input response models on external RNA recovery time courses."""
import argparse
from pathlib import Path
from statistics import mean

import numpy as np

from cross_line_withdrawal import hash_file, read, save
from read_tgfb_withdrawal import jain, johnson
from score_tgfb_withdrawal import SOURCES
from withdrawal_pulse import ROOT, forecasts

SCALES=(0., .25, .5, .75, 1.)


def summarize(values):
    return {m: float(np.mean([np.mean(list(days.values()),axis=0) for days in duration.values()],axis=0))
            for m,duration in values.items()}


def assess(fit,source,results):
    for name,digest in SOURCES.items():
        if hash_file(source/name)!=digest:
            raise ValueError(f'Changed recipient input {name}')
    enrolled=set(fit['genes'])
    records=read(results/'tgfb_withdrawal.json.gz')['primary']
    previous=set()
    for study in records.values():
        for task in ('treatment_only','measured_start'):
            for clocks in study[task]['records'].values():
                for rows in clocks.values():
                    previous.update(rows)
    native=set(read(results/'tgfb_lab_consensus_fit.json.gz')['gains'])
    nano,_,_=jain(source/'jain',('GAPDH','HPRT1','PGK1'))
    rna=johnson(source/'johnson',enrolled)['interpolated']
    experiments={'Jain':nano,'Johnson':rna}
    indices={g:i for i,g in enumerate(fit['genes'])}
    absolute, matched_native, counts = {}, {}, {}
    for study, durations in experiments.items():
        absolute[study]={}
        counts[study]={}
        matched_native[study]={}
        for on, clocks in durations.items():
            native_file=read(results/f'tgfb_native_washout_{on}_tight.json.gz')
            for off, obs in clocks.items():
                methods=forecasts(fit,on,off)
                keep=set(obs)&enrolled
                for panel,genes in [('all',keep),('native',keep&native),('previously_unscored',keep-previous)]:
                    if not genes:
                        continue
                    group='induction' if off==0 else 'recovery'
                    roster=sorted(genes)
                    selected=[indices[g] for g in roster]
                    truth=np.array([obs[g] for g in roster])
                    err=absolute[study].setdefault(group,{}).setdefault(panel,{})
                    counts[study].setdefault(panel,{})[on]=len(roster)
                    for method,curve in methods.items():
                        values=curve[selected]
                        for scale in SCALES:
                            err.setdefault(method,{}).setdefault(scale,{}).setdefault(on,{})[off] = float(np.abs(scale*values-truth).mean())
                    if panel=='native' and off:
                        ix=native_file['days_off'].index(off)
                        parent={}
                        for method, profile in native_file['rna_log2'].items():
                            parent['native_'+method]=mean(abs(profile[g][ix]-obs[g]) for g in roster)
                        old=records[study]['treatment_only']['records'][str(on)][str(off)]
                        parent.update({'reduced_'+m:mean(abs(old[g][m]-obs[g]) for g in roster)
                                       for m in ('abrupt','duration_memory')})
                        matched_native[study].setdefault(on,{})[off]=parent
    out={}
    for study,groups in absolute.items():
        peer=next(v for lab,v in absolute.items() if lab!=study)
        peer_curves=peer['recovery']['all']
        scales={m:min(SCALES,key=lambda w:mean(mean(days.values()) for days in curves[w].values()))
                for m,curves in peer_curves.items()}
        out[study]={'scales_fitted_on_other_study':scales,'panel_counts':counts[study],'groups':{}}
        for group,panels in groups.items():
            for panel,curves in panels.items():
                all_clocks={m:values[1.] for m,values in curves.items()}
                out[study]['groups'].setdefault(group,{})[panel]={
                    'frozen':summarize(all_clocks),
                    'peer_scaled':summarize({m:values[scales[m]] for m,values in curves.items()}),
                    'clock_mae':all_clocks}
        out[study]['matched_native_clock_mae']=matched_native[study]
        out[study]['matched_native_mae']={m:mean(mean(vals[m] for vals in days.values()) for days in matched_native[study].values())
                                          for m in next(iter(next(iter(matched_native[study].values())).values()))}
    return out


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('sources',type=Path)
    cli.add_argument('output',type=Path)
    args=cli.parse_args()
    results=ROOT/'results'
    fit_file=results/'withdrawal_pulse_frozen.json.gz'
    fit=read(fit_file)
    if fit['code_sha256'] != hash_file(ROOT/'scripts/withdrawal_pulse.py') or fit['plan_sha256'] != hash_file(ROOT/'docs/WITHDRAWAL_PULSE_PLAN.md'):
        raise ValueError('Source or plan changed after forecast freeze')
    save(args.output, {'studies':assess(fit,args.sources,results),'fit_sha256':hash_file(fit_file),
                       'original_target_sha256':SOURCES,'scorer_sha256':hash_file(Path(__file__))})
