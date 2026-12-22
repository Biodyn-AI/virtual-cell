from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from slow_cycle_transfer import historical_scores


def test_historical_scores_use_nonzero_times_and_common_four_gene_panels():
    genes = ('CCNA2','CCNE1','CDC25A','CDK1')
    archive = {g:{'observed_log2':[0.,1.,2.]} for g in genes}
    models = {a:{g:{'rna_fold':folds} for g in genes} for a,folds in
              [('selected',[1.,1.,1.]),('e2f_cycle',[1.,2.,2.]),('e2f_slow_cycle',[1.,1.,4.])]}
    evaluated = historical_scores(archive,models)
    assert evaluated['all']['mae']['no_change'] == 1.5
    assert evaluated['all']['mae']['e2f_cycle'] == .5
    assert evaluated['first_sample']['mae']['e2f_slow_cycle'] == 1.
    with pytest.raises(ValueError):
        historical_scores({'CCNA2':archive['CCNA2']},models)
