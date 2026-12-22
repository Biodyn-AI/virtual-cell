"""Small independent examples for the reference human RNA turnover annotation."""
from itertools import product
import numpy as np
import pytest
from scripts import systems_decay_atlas as atlas


def test_coding_boundaries_stop_and_both_orientations():
    plus = [(1,2),(4,7),(9,13),(15,17),(25,26),(30,33)]
    minus = [(41,44),(51,52),(55,57),(65,69),(71,74),(80,81)]
    for spans,strand in ((plus,'+'),(minus,'-')):
        # Junctions 2,6,11,14,16. Coding occupies [2,11), stop [11,14).
        values = atlas.splice(spans,strand,2,9,20)
        np.testing.assert_allclose(values,[1,1,2,1,1000/9,0,1,0,4,5,2])
    with pytest.raises(ValueError):
        atlas.splice(plus,'-',2,9,21)
    with pytest.raises(ValueError):
        atlas.splice([(1,4),(4,6)],'+',0,3,7)


def test_one_exon_and_one_codon():
    np.testing.assert_equal(atlas.splice([(1,6)],'-',0,3,6),[0,0,0,0,0,0,0,0,3,3,0])
    codons,pairs = atlas.counts('ATGTGA',0,3)
    np.testing.assert_equal(codons.sum(1),[1,0,0])
    np.testing.assert_equal(pairs.sum(1),[0,2,0,0,0])


def test_overlapping_cores_and_ties():
    np.testing.assert_equal(atlas.runs('CATT TATT TAC'.replace(' ','')),[2,1,9,9,0,0,1,1])
    np.testing.assert_equal(atlas.runs('TTATTTATTCATTTAC'),[2,2,9,14,2,2,0,7])
    np.testing.assert_equal(atlas.runs('CATTTACATTTAC'),[2,2,5,10,0,0,1,7])
    np.testing.assert_equal(atlas.runs('ATTT'),[0,0,0,0,np.nan,np.nan,np.nan,np.nan])


def test_every_short_word_matches_brute_force():
    for n in range(10):
        for letters in product('AT',repeat=n):
            s = ''.join(letters)
            got = atlas.runs(s)
            starts = [i for i in range(n-4) if s[i:i+5]=='ATTTA']
            assert got[0]==len(starts)
            longest = 0
            for i in starts:
                for left in range(i+1):
                    for right in range(i+5,n+1):
                        if all(s[j]=='ATTT'[(j-i)%4] for j in range(left,right)):
                            longest = max(longest,right-left)
            assert got[2]==longest


def test_counts_keep_frame_and_no_cross_region_pairs():
    z = 'CC'+'ATGAAATTTCCC'+'TAG'+'AAAA'
    codons,pairs = atlas.counts(z,2,12)
    np.testing.assert_equal(codons.sum(1),[4,1,1])
    np.testing.assert_equal(pairs.sum(1),[1,11,3,3,3])
    assert codons[1,atlas.CODONS.index('ATG')]==1
    assert codons[2,atlas.CODONS.index('CCC')]==1
    assert pairs[2,atlas.PAIRS.index('AA')]==3
    with pytest.raises(ValueError):
        atlas.counts(z,2,11)
    with pytest.raises(ValueError):
        atlas.counts(z+'N',2,12)
