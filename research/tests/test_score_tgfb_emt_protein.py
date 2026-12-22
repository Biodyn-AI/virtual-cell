from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))


def test_clock_mapping_recovers_a_permuted_plex_design_without_between_protein_abundance_shortcuts():
    from score_tgfb_emt_protein import map_channels

    rng=np.random.default_rng(22)
    centered=rng.normal(size=(80,3,10))
    pattern=rng.permutation(10)
    raw=centered[:,[2,0,1],:][:,:,pattern]+rng.uniform(10,100,(80,3,1))
    author=centered+rng.uniform(0,5,(80,3,1))
    mapping=map_channels(raw,author)
    assert mapping['raw_to_author_plex']==[2,0,1]
    assert mapping['raw_to_author_clock']==[pattern.tolist()]*3
    assert min(v for row in mapping['matched_correlations'] for v in row)>.9999


def test_score_uses_biological_within_plex_ratios_and_gene_equal_weight():
    from score_tgfb_emt_protein import paired_stock_score

    groups={'A':[1.,2.,3.], 'B':[0.,-1.,-2.]}
    models={'test':{'A':1.5,'B':-1.}}
    s=paired_stock_score(groups,models)
    assert s['models']['test']['mae']==pytest.approx(.25)
    assert s['models']['constant']['mae']==pytest.approx(1.5)
    assert s['models']['test']['omit_one_plex_mae']==pytest.approx([.75,.25,.25])
