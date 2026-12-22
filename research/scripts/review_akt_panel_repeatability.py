"""Separate held-plate repeatability, cross-drug transfer, and independent preprocessing reproducibility."""
from statistics import mean,median

from score_akt_inhibitor_panel import L2,L3
from score_flat90_transfer import RESULTS,read_json,require,save,sha


def held_repeats(records):
    out={}
    for key,experiment in records.items():
        wells=experiment['plates']
        if len(wells)<2:continue
        predictions={p:median(x for other,x in wells.items() if other!=p) for p in wells}
        constant=mean(abs(x) for x in wells.values())
        error=mean(abs(wells[p]-v) for p,v in predictions.items())
        lo,hi=min(wells.values()),max(wells.values())
        out[key]=dict(held_plate_prediction=predictions,held_mae=error,constant_mae=constant,
                      all_same_sign=lo>0 or hi<0,sign=1 if lo>0 else -1 if hi<0 else 0,minimum_absolute=min(map(abs,wells.values())))
    return out


def audit():
    primary=read_json(L3);level2=read_json(L2);all_studies={};novel=None
    for study,rows in primary['studies'].items():
        native_scores=rows['scores']['all']['previously_unopened']['gene_mae']
        if novel is None:novel=sorted(native_scores['constant'])
        require(set(novel)==set(native_scores['constant']),'Disjoint recipient roster')
        alternative=level2['studies'][study]['variants']['centered_log2_vs_vehicle']['contrasts']
        reliabilities={}
        for gene,cases in rows['contrasts'].items():
            primary_repeats=held_repeats(cases);sensitivity=held_repeats(alternative.get(gene,{}))
            shared=sorted(primary_repeats.keys()&sensitivity.keys())
            consistently_measured=[k for k in shared if primary_repeats[k]['sign']!=0 and
                                    primary_repeats[k]['sign']==sensitivity[k]['sign']]
            reliabilities[gene]=dict(primary_repeats=primary_repeats,L2_repeats=sensitivity,shared_conditions=shared,
                consistent_plate_sign_both_preprocessings=consistently_measured,
                L2_vs_L3_condition_mae=mean(abs(cases[k]['observed']-alternative[gene][k]['observed']) for k in shared)
                if shared else None)
        primary_dose=10. if study=='MK2206' else 3.33
        panel_repeats={}
        for clock,keys in [('3h',[f'3:{primary_dose}']),('24h',[f'24:{primary_dose}']),('all',None)]:
            summary={}
            for gene in novel:
                values=reliabilities[gene]['primary_repeats']
                selected=[v for k,v in values.items() if keys is None or k in keys]
                summary[gene]={name:mean(r[name] for r in selected) for name in ('held_mae','constant_mae')}
            panel_repeats[clock]=dict(genes=summary,mae={name:mean(x[name] for x in summary.values()) for name in ('held_mae','constant_mae')},
                                      n_gain_0p01=sum(x['constant_mae']-x['held_mae']>.01 for x in summary.values()))
        all_studies[study]=dict(reliability=reliabilities,panel_repeatability=panel_repeats)
    joint={}
    for subset in ('primary','all'):
        joint[subset]={}
        for panel in ('previously_unopened','historical_misses'):
            comparison={}
            for arm in ('native','all_nominal','disjoint_nominal','disjoint_near'):
                scores=[primary['studies'][s]['scores'][subset][panel]['gene_mae'] for s in all_studies]
                gains={g:[v['constant'][g]-v[arm][g] for v in scores] for g in scores[0]['constant']}
                comparison[arm]=dict(per_gene=gains,positive_in_both=[g for g,x in gains.items() if min(x)>0],
                                     gain_0p01_in_both=[g for g,x in gains.items() if min(x)>.01])
            joint[subset][panel]=comparison
    jointly_reliable={}
    for clock in (3,24):
        joint_rows={}
        for symbol in [*novel,'MYC','CDKN1B']:
            pairs=[];effects=[]
            for study,dose in [('MK2206',10.),('AKTi12',3.33)]:
                r=all_studies[study]['reliability'][symbol];key=f'{clock}:{dose}'
                pairs.append(key in r['consistent_plate_sign_both_preprocessings'])
                effects.append(primary['studies'][study]['contrasts'][symbol][key]['observed'])
            if all(pairs) and effects[0]*effects[1]>0:joint_rows[symbol]=effects
        jointly_reliable[clock]=joint_rows
    return dict(studies=all_studies,cross_drug_gains=joint,consistent_sign_every_primary_plate_both_drugs_both_levels=jointly_reliable,
                primary_sha256=sha(L3),level2_sha256=sha(L2))


if __name__=='__main__':
    save(RESULTS/'akt_inhibitor_broad_panel_repeatability.json.gz',audit())
