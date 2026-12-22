from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from audit_fzr1_rna_pool import pool_shares


def test_normalization_includes_unmodeled_genes_and_preserves_the_pair_ratio():
    x=pool_shares({'CDH1':18.,'FZR1':3.},total=300.)
    assert x['per_million']=={'CDH1':60000.,'FZR1':10000.}
    assert x['cdh1_over_fzr1']==6.
    with pytest.raises(ValueError):
        pool_shares({'CDH1':18.,'FZR1':3.},total=10.)
