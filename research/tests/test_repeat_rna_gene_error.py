import numpy as np
import pytest
from repeat_rna_gene_error import gene_error_components, project_forecasts


def test_a_gene_cannot_set_its_own_shared_offset():
    # The first gene can use only the last row: the two middle rows share
    # either its fold or its chromosome.
    counts = np.array([[[6,10],[4,10],[3,10]], [[6,10],[4,10],[6,10]],
                       [[6,10],[4,10],[2,10]], [[6,10],[4,10],[1,10]]])
    folds = [0,0,1,1]
    chrom = ['chr1','chr2','chr1','chr2']
    slopes = {str(f):{c:-.5 for c in set(chrom)} for f in set(folds)}
    anchor, mean, term = gene_error_components(counts,folds,chrom,slopes)
    previous = ((4.5/11)**2)/(6.5/11)
    assert mean[0] == pytest.approx(.1-previous)
    assert term[0] == pytest.approx(-.5*(.3-.1)/3)
    raw = np.full((4,2),.25)
    level, gene, direct = project_forecasts(raw,anchor,mean,term)
    np.testing.assert_array_equal(level[:,0],level[:,1])
    assert gene[0,0] == pytest.approx((.25+np.clip(anchor[0]+mean[0]+term[0],0,1))/2)
    assert direct[0,0] == pytest.approx(.25+term[0])


def test_rejects_missing_counts_and_incomplete_cohort():
    slopes={'0':{'chr1':0.}}
    with pytest.raises(ValueError):
        gene_error_components(np.zeros((1,3,2),int),[0],['chr1'],slopes)
    with pytest.raises(ValueError):
        gene_error_components(np.tile([2,10],(1,3,1)),[0],['chr1'],slopes)
