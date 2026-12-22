"""Contrast two- and four-hour inhibitor endpoints within the same Ram day and EGF dose."""
from statistics import mean,median
from review_lincs_level3 import read_archive
from score_ram_nuclear_myc import ROOT

SCORED='d313da569f0f9dfd569c77d4076f064c1942e0b42ed252c4856917e72583c3cd'


def paired_recovery(rows):
    arms={}
    for r in rows:
        if r['arm']=='full' and r['clock']==16 and r['residual']==.1 and r['ng_ml']>0 and r['pd_h'] in (2,4):
            for day,v in r['days'].items():
                arms.setdefault((int(day),r['ng_ml']),{})[r['pool'],r['pd_h']]=v
    pairs=[]
    for (day,dose),endpoints in sorted(arms.items()):
        if len(endpoints)==4:
            pairs.append(dict(day=day,ng_ml=dose,cMyc=endpoints['cMyc',4]-endpoints['cMyc',2],
                              ppERKnuc=endpoints['ppERKnuc',4]-endpoints['ppERKnuc',2]))
    return dict(n=len(pairs),MYC_recovers=sum(v['cMyc']>0 for v in pairs),pERK_recovers=sum(v['ppERKnuc']>0 for v in pairs),
                MYC_recovers_without_pERK_recovery=sum(v['cMyc']>0 and v['ppERKnuc']<=0 for v in pairs),
                median_paired_change={pool:median(v[pool] for v in pairs) for pool in ('cMyc','ppERKnuc')},pairs=pairs)


def review():
    source,_=read_archive(ROOT/'results/ram_nuclear_myc_transfer.json.gz',SCORED)
    rows=source['conditions']
    days={}
    for day in ('1','2','3'):
        for pool in ('cMyc','ppERKnuc'):
            for family,residual in [('PD',.1),('EGF',1.)]:
                for arm in ('parent','half','full'):
                    subset=[v for v in rows if v['clock']==16. and v['pool']==pool and day in v['days']
                            and v['arm']==arm and v['residual']==residual and v['predicted_log2'] is not None]
                    days[f'{day}|{pool}|{family}|{arm}']=dict(n=len(subset),model_mae=mean(abs(x['predicted_log2']-x['days'][day]) for x in subset),
                                                           constant_mae=mean(abs(x['days'][day]) for x in subset))
    return dict(posthoc=True,input_sha256=SCORED,paired_positive_EGF=paired_recovery(rows),by_day=days)


if __name__=='__main__':
    from score_flat90_transfer import save
    save(ROOT/'results/ram_nuclear_paired_recovery.json',review())
