"""Replay all saved run ratios without pooling or exchanging experiments."""
import hashlib
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
PINS={'results/egf_glycolysis_metabolomics_score.json':'49eb172d42ebca7ff5a93953a2974bcb9922f8be0faa5405d88ac5fb5a84927a',
      'results/mcf10a_egf_polar_metabolites.json':'7b552feb03075fa3b7272b190ce19b852e6d5f31772c91f85a1556652dd5b27b'}


def main():
    documents={}
    for path,expected in PINS.items():
        body=(ROOT/path).read_bytes()
        if hashlib.sha256(body).hexdigest()!=expected:raise ValueError('Input identity')
        documents[path]=json.loads(body)
    score=documents['results/egf_glycolysis_metabolomics_score.json']
    assay=documents['results/mcf10a_egf_polar_metabolites.json']
    assert assay['runs']==['ALH210325','ALH210326'] and assay['ratio_order_hours']==[24,48]
    assert len(score['stock_to_assay'])==9
    rows=[]
    for stock,label in score['stock_to_assay'].items():
        wells=assay['metabolites'][label]['values']
        assert len(wells)==2 and all(len(row)==9 for row in wells)
        for j,hour in enumerate([24,48]):
            replay=[math.fsum(run[3*(j+1):3*(j+2)])/math.fsum(run[:3]) for run in wells]
            published=score['comparisons'][stock][str(hour)]['observed_run_folds']
            assert len(published)==2 and all(math.isclose(a,b,rel_tol=1e-14,abs_tol=1e-15)
                                           for a,b in zip(replay,published))
            rows.append(dict(stock=stock,hours=hour,published=published,recomputed=replay))
    ratios={str(h):[score['comparisons']['F16BP'][str(h)]['observed_run_folds'][i]/
                       score['comparisons']['ATP'][str(h)]['observed_run_folds'][i] for i in range(2)] for h in [24,48]}
    report=dict(schema='egf_metabolite_run_order_check_v1',passed=True,input_sha256=PINS,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),run_order=assay['runs'],
        all_nine_by_two_times_verified=True,checks=rows,
        maximum_absolute_replay_difference=max(abs(a-b) for row in rows for a,b in zip(row['published'],row['recomputed'])),
        F16BP_over_ATP_ratio_of_condition_folds=ratios,
        scope='Saved normalized technical-well rows and published run vectors; common biological run ordering, no new primary archive acquisition')
    with (ROOT/'results/egf_metabolite_run_order_check.json').open('x') as stream:
        json.dump(report,stream,sort_keys=True,separators=(',',':'),allow_nan=False);stream.write('\n')


if __name__=='__main__':main()
