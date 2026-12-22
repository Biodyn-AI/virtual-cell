import gzip
import json
from pathlib import Path
from scripts import systems_cd4_reconcile_score as m


def test_retain_all_63551_and_evaluate_controls():
    with gzip.open(Path(__file__).parents[1]/'results/systems_cd4_scale_comparisons.json.gz') as f:
        last = json.load(f)
    labels,spec,groups = m.roster(last['methods'])
    assert len(labels)==len(spec)==len(set(labels))==68587
    assert [labels[i] for i in groups['previous'][1]]==last['labels']
    assert len(groups['full'][1])==68586
    assert len(groups['separate'][1])==67947
    assert all(213 not in spec[j][:2] for j in groups['separate'][1])
    assert len(groups['individuals'][1])==213
    assert len(groups['conventional_public'][1])==1001
    for name in m.m.NAMES[:-1]+['shared916','reliable920','feedback924','hurdle927','marginal931','precision942','scale943']:
        assert groups[name]==(213,[labels.index(name)])
    raw = labels.index('scale943/raw')
    assert raw not in groups['raw_full'][1] and len(groups['raw_full'][1])==68586
    assert groups['raw_previous']==(raw,[labels.index('precision941/full')])
