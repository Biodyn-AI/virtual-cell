"""Apply the locked two-donor qPCR selector to the original MCF10A RNA studies."""
import argparse
from pathlib import Path
from statistics import mean

import numpy as np

from cross_line_withdrawal import hash_file, read, save
from read_tgfb_withdrawal import jain, johnson
from score_tgfb_withdrawal import SOURCES
from withdrawal_order import predict
from withdrawal_pulse import ROOT


def replay(source,fit):
    for name,expected in SOURCES.items():
        if hash_file(source/name)!=expected:
            raise ValueError('Changed external MCF10A input')
    results=ROOT/'results'
    indices={g:i for i,g in enumerate(fit['genes'])}
    native=set(read(results/'tgfb_lab_consensus_fit.json.gz')['gains'])
    prior=read(results/'withdrawal_pulse_frozen.json.gz')
    shared=set(prior['genes'])
    n,_,_=jain(source/'jain',('GAPDH','HPRT1','PGK1'))
    j=johnson(source/'johnson',set(indices))
    experiments={'Jain':n,'Johnson':j['interpolated'],'Johnson_early_reference':j['day2'],'Johnson_late_reference':j['day20']}
    output={}
    for lab,durations in experiments.items():
        clocks, sizes={},{}
        for on,day_table in durations.items():
            parent=read(results/f'tgfb_native_washout_{on}_tight.json.gz')
            for off,rows in day_table.items():
                if not off:
                    continue
                modeled=predict(fit,on,off)
                for key,genes in [('all',set(rows)&indices.keys()),('native',set(rows)&indices.keys()&native),
                                  ('earlier_native_overlap',set(rows)&indices.keys()&native&shared)]:
                    selected=sorted(genes)
                    ix=[indices[g] for g in selected]
                    actual=np.array([rows[g] for g in selected])
                    errors={method:float(np.abs(f[ix]-actual).mean()) for method,f in modeled.items()}
                    if key!='all':
                        column=parent['days_off'].index(off)
                        errors['native_abrupt']=mean(abs(parent['rna_log2']['abrupt'][g][column]-rows[g]) for g in selected)
                    clocks.setdefault(key,{}).setdefault(on,{})[off]=errors
                    sizes.setdefault(key,{})[on]=len(genes)
        output[lab]={'genes':sizes,'clock_mae':clocks,'mae':{
            k:{m:mean(mean(rec[m] for rec in d.values()) for d in o.values())
               for m in next(iter(next(iter(o.values())).values()))} for k,o in clocks.items()}}
    return output


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source',type=Path)
    cli.add_argument('frozen',type=Path)
    cli.add_argument('output',type=Path)
    args=cli.parse_args()
    save(args.output,{'studies':replay(args.source,read(args.frozen)),'model_digest':hash_file(args.frozen),
                      'source_sha256':SOURCES})
