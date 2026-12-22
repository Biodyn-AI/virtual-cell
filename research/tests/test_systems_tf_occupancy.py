"""Study 744. Confirm that all evidence meets at one genomic position."""
from collections import Counter
import gzip

import numpy as np
import pytest
from scripts import systems_tf_occupancy as tf


def test_union_and_simultaneous_intersection():
    a = tf.merge([(5,10),(0,6),(15,19),(5,10)])
    b = tf.merge([(10,13),(14,17)])
    assert a==[(0,10),(15,19)]
    assert tf.intersection(a,b)==[(15,17)]
    index = tf.index_intervals(a)
    assert not tf.touches(index,10,15)
    assert tf.touches(index,14,16)
    assert tf.touches(index,1,2)


def test_same_cluster_must_overlap_accessible_part_of_window():
    centers = tf.center_index([(90000,1),(20000,0)])
    active = tf.access([(19000,19004),(20700,20709),(20701,20711)],
                       [(18999,19000),(19004,19040),(20705,20712)])
    assert list(tf.hits(18975,19010,centers,active,False))==[(0,('promoter','growth','low'))]
    assert list(tf.hits(20701,20716,centers,active,False))==[(0,('promoter','growth','low','paired'))]
    assert list(tf.hits(20701,20716,centers,active,True))==[(0,('upstream','upstream_paired'))]
    # The last base of the included promoter is 21000.
    assert list(tf.hits(21001,21020,centers,active,False))==[]
    assert list(tf.hits(21000,21001,centers,active,False))==[(0,('promoter',))]


def test_simultaneous_support_outside_core_does_not_count_within():
    centers = tf.center_index([(30000,2),(30000,3)])
    active = tf.access([(30250,30260)],[(30251,30255)])
    assert list(tf.hits(30000,30256,centers,active,False))==[
        (i,('promoter','growth','low','paired')) for i in [2,3]]
    active = tf.access([(30250,30260)],[(30250,30251)])
    assert all(v[-1]=='core_paired' for _,v in tf.hits(30000,30256,centers,active,False))


def test_opposite_upstream_displacement_and_missing_chromosomes():
    assert tf.shift(30000,'+')==20000 and tf.shift(30000,'-')==40000
    with pytest.raises(ValueError):
        tf.shift(30000,'')
    active = tf.access([(25000,25001)],[])
    index = tf.center_index([(25000,8)])
    assert list(tf.hits(25000,25001,index,active,False))==[(8,('promoter','growth'))]
    assert list(tf.hits(25000,25001,tf.center_index([]),active,True))==[]


def test_reader_handles_chromosomes_repeated_peaks_and_unmatched_factors(tmp_path):
    p = tmp_path/'tf.gz'
    active = tf.access([(30000,30050)]*2,[(30001,30010)])
    panels = {'1':(tf.center_index([(30000,0)]),tf.center_index([]),active),
              'Y':(tf.center_index([(30000,1)]),tf.center_index([]),tf.access([],[]))}
    with gzip.open(p,'wt') as f:
        f.write('chr1\t29999\t30010\tX\t502\tcell\n'*2)
        f.write('chrY\t29998\t30004\tZ\t0\tcell\n')
        f.write('chrM\t1\t5\tZ\t9\tcell\n')
    factors,counts,run = tf.scan(p,panels,{'1':40000,'Y':40000},2)
    assert factors==['X','Z']
    assert run==Counter(used=3,other=1)
    np.testing.assert_equal(counts['paired'],[[2,0],[0,0]])
    np.testing.assert_equal(counts['promoter'],[[2,0],[0,1]])
    with gzip.open(p,'wt') as f:
        f.write('chr1\t1000\t40001\tX\t503\tcell\n')
    with pytest.raises(ValueError):
        tf.scan(p,panels,{'1':40000,'Y':40000},2)


def test_overlap_algorithm_matches_literal_sets():
    rng = np.random.default_rng(744)
    centers = tf.center_index([(4000,0),(5000,1),(7200,2)])
    for _ in range(50):
        a,b = [[(int(v),int(v+170)) for v in rng.integers(2600,9000,14)] for _ in range(2)]
        both = set().union(*(range(*p) for p in a))&set().union(*(range(*p) for p in b))
        lo = int(rng.integers(2500,8600))
        hi = lo+int(rng.integers(1,2400))
        hits = dict(tf.hits(lo,hi,centers,tf.access(a,b),False))
        for i,c in enumerate([4000,5000,7200]):
            for tag,r in [('paired',1000),('core_paired',250)]:
                overlap = any(x in both for x in range(max(lo,c-r),min(hi,c+r+1)))
                assert (tag in hits.get(i,()))==overlap
