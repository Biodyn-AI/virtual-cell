import numpy as np
import pytest

from scripts.systems_feedback_score import chromosome, match_at_day, benchmarks


def test_chromosomes_include_alternate_loci_on_the_same_chromosome():
    assert [chromosome(x) for x in ('12 alternate reference locus','13cen GRCh38 ','X','Y','9')] == [
        '12','13','X','Y','9']
    assert chromosome('mitochondria')=='MT'
    assert chromosome('not on reference assembly')=='unplaced'
    with pytest.raises(ValueError):
        chromosome('unknown')


def test_mclean_pairing_keeps_only_complete_genes_across_assays_at_one_day():
    m = (np.array(['A','B','C','D']),np.array([1440]),np.array([[1],[2],[3],[np.nan]]))
    p = (np.array(['C','A','D','B']),np.array([60,1440]),
         np.array([[0,4],[1,2],[0,9],[2,np.nan]]))
    for sample in match_at_day(m,p):
        assert sample[0].tolist()==['A','C']
        assert sample[1].tolist()==[1440]
    assert match_at_day(m,p)[1][2].ravel().tolist()==[2,4]
    with pytest.raises(ValueError):
        match_at_day(m,(p[0],np.array([60,120]),p[2]))


def test_repeated_zeros_and_precision_checks_are_separate_from_field():
    names = ['zero','594.full','594.standard','601.half_step','601.full',
             '603.full','603.tiny8','603.tiny12','603.global_cap']
    assert benchmarks(names)==['zero','594.full','601.full','603.full','603.global_cap']
