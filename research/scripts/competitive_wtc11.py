"""Freeze WTC-11 forecasts from H1 training and public KOLF donors, then score separate receiving data."""
import argparse
from collections import Counter
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from competitive_arc_reference import digest, read_splits
from competitive_arc_reference_kolf import measured
from competitive_arc_reference_quantitative import parts, forecast, REFERENCE
from competitive_crispri import dump, load
from competitive_de_rank_joint_predict import predict
from competitive_pluripotent_inputs import nour


def resolve_guides(path, donor_names):
    with gzip.open(path, 'rt') as stream:
        ids=[row['protospacer_ID'] for row in csv.DictReader(stream, delimiter='\t')]
    symbols=sorted({label.split(':')[0] for label in ids if not label.startswith('non-targeting_')})
    return symbols, sorted(set(symbols).intersection(donor_names))


def freeze(package, upstream, roster, spec, output):
    output.mkdir(parents=True, exist_ok=True)
    raw=package/'raw'
    catalog=json.loads((raw/'nour_meta.json').read_bytes())
    library, queries=resolve_guides(roster, catalog['perts'])
    reg=load(raw/'axis.json.gz')
    genes=reg['genes']
    axis=reg['targets']+sorted(set(queries)-set(reg['targets']))
    training=sorted(read_splits(raw)['Training'])
    source=nour(raw,axis,genes)
    qi=np.array([axis.index(t) for t in queries])
    np.savez_compressed(output/'donors.npz', genes=np.array(genes), targets=np.array(queries), nour=source[qi])
    predict(package,queries,None,output/'joint.json.gz',output/'donors.npz')
    joint=load(output/'joint.json.gz')
    truth,sd=measured(raw/'official_train_means.npz','train',training,genes)
    with np.load(raw/'official_train_means.npz') as donor:
        index={g:i for i,g in enumerate(donor['genes'].tolist())}
        ctrl=donor['mean'][donor['groups'].tolist().index('non-targeting'),[index[g] for g in genes]]
    components=parts(upstream, {'nour':source*sd}, axis, genes, truth, training, queries)
    np.savez_compressed(output/'forecasts.npz',targets=np.array(queries),genes=np.array(genes),
                       joint=np.stack([joint['targets'][t]['mean_difference'] for t in queries]),
                       liu=forecast(components,REFERENCE,ctrl))
    info=dict(all_library_targets=library,targets=queries,readouts=len(genes),
              overlaps={k:sorted(set(queries)&set(names)) for k,names in read_splits(raw).items()},
              donor_readout_counts={t:int(np.isfinite(source[i]).sum()) for t,i in zip(queries,qi)},
              joint_choice=joint['selected'],liu_choice=REFERENCE,liu_source=digest(upstream/'liu_linear.py'),
              donors=digest(output/'donors.npz'),forecasts=digest(output/'forecasts.npz'),spec=digest(spec))
    dump(output/'seal.json.gz',info)
    print('Sealed',len(queries),'queries',info['forecasts'],info['overlaps'],flush=True)


def matched_effects(sums,counts,targets,minimum=50):
    batches=sorted({b for b,t in counts if t=='NT' and counts[b,t]>=minimum})
    kept=[];means=[];coverage={}
    for target in targets:
        eligible={b:counts[b,target] for b in batches if counts.get((b,target),0)>=minimum}
        if not eligible:continue
        total=sum(eligible.values())
        # A cell is compared to a control processed in its own sequencing library.
        change=sum((sums[b,target]/n - sums[b,'NT']/counts[b,'NT'])*n/total for b,n in eligible.items())
        kept.append(target);means.append(change);coverage[target]=eligible
    if not kept:raise ValueError('No library has matched targets and controls with sufficient cells')
    return kept,np.stack(means),coverage


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('package','upstream','roster','spec','output'):p.add_argument(key,type=Path)
    freeze(**vars(p.parse_args()))
