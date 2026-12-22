"""Synthetic BEDPE, BED and accessibility fixtures for the 745 contact prior."""
import gzip

import numpy as np
import pytest

from scripts import systems_tf_contacts as contact
from scripts import systems_tf_occupancy as occ


def bed(path,lines):
    with gzip.open(path,'wt') as f:
        for record in lines:
            print(*record,sep='\t',file=f)
    return path


def test_cis_reader_deduplicates_before_both_orientations(tmp_path):
    a=('chr1',0,5000,'chr1',50000,55000)
    lines=[(*a,'unused'),(*a[3:],*a[:3]),(*a[:3],'chrX',0,5000),(*a[:3],'chrUn',2,3)]
    loops,report=contact.read_loops(bed(tmp_path/'a.gz',lines),{'1':100000,'X':100000})
    assert loops=={'1':[(0,5000,50000,55000)]}
    assert [report[k] for k in ('cis','duplicate','trans','other')]==[1,1,1,1]
    for r in [('1',0,0,'1',5,9),('1',0,1,'X',1,100001),('1',-1,4,'1',5,6)]:
        with pytest.raises(ValueError):
            contact.read_loops(bed(tmp_path/'b.gz',[r]),{'1':100000,'X':100000})


def panel(tss,tracks=([],[])):
    n=len(tss)
    centers=occ.center_index([(c,i) for i,c in enumerate(tss) if c>=0])
    prior=dict(eligible=np.array(tss)>=0,chromosome=np.repeat('1',n),
               available=np.ones((n,2),bool),tss0=np.asarray(tss))
    return prior,{'1':(centers,None,occ.access(*tracks))}


def test_inclusive_promoter_distance_and_opposite_anchor():
    # Promoter ends at 11001. A distal interval starting at 20000 is exactly 10 kb away.
    p,context=panel([10000,20500,10000,-1])
    loops={'1':[(11000,11002,20000,21000),(11001,11003,25000,26000),
                (10999,11001,19999,21000),(8999,9000,30000,31000)]}
    spans,stats,masks=contact.geometry(loops,p,{'1':100000},context)
    assert spans['1']==[(20000,21000,0,False),(40000,41000,0,True),
                         (20000,21000,2,False),(40000,41000,2,True)]
    np.testing.assert_array_equal(stats['loop_count'],[1,0,1,0])
    np.testing.assert_array_equal(masks['paired'],[1,1,1,0])
    for end,valid in [(10501,True),(10502,False)]:
        windows,_,flags=contact.geometry({'1':[(9500,end,20000,21000)]},p,{'1':100000},context)
        assert ((9500,end,1,False) in windows['1'])==valid
        if valid:
            assert not flags['shifted_paired'][1]


def test_chromosome_and_channel_availability_and_shift_edge():
    p,ctx=panel([10000,80000])
    p['available'][0,1]=False
    windows,features,masks=contact.geometry({'1':[(9000,9500,80000,82000)]},p,{'1':100000},ctx)
    np.testing.assert_array_equal(masks['low'],[False,True])
    np.testing.assert_array_equal(masks['unfiltered'],[True,True])
    assert not masks['shifted_paired'].any()
    assert all(not x[3] for x in windows['1'])
    assert features['has_contact'].all()
    _,_,absent=contact.geometry({},p,{'1':100000},ctx)
    assert not any(v.any() for v in absent.values())


def test_union_same_base_inclusive_and_shift_controls(tmp_path):
    p,ctx=panel([10000,51000], ([(50000,50004),(50020,50030),(55000,55003),(75000,75003)],
                                [(50004,50007),(50027,50029),(55001,55003),(75002,75010)]))
    loops={'1':[(9500,11000,50000,56000),(9500,11000,54000,57000),
                (9990,10000,50000,56000)]}
    windows,stats,_=contact.geometry(loops,p,{'1':100000},ctx)
    assert [stats[k][0] for k in ('loop_count','distal_count','merged_count','merged_bp')]==[3,2,1,7000]
    intervals=[(49990,50007,'a'),(50015,50030,'b'),(55000,55005,'a'),(55000,55005,'a'),
               (55000,55005,'b'),(57000,57010,'b'),(75000,75005,'b'),(9000,55003,'c')]
    # First two touch another promoter. Last one touches the focal promoter.
    rows=[('chr1',s,e,label,1,'x') for s,e,label in intervals]
    counts,log=contact.scan(bed(tmp_path/'test.gz',rows),p,{'1':100000},ctx,['a','b','c'],windows)
    assert log['used']==len(rows)
    assert counts['paired'][0].tolist()==[1,1,0]
    assert counts['inclusive_paired'][0].tolist()==[1,2,0]
    assert counts['shifted_paired'][0].tolist()==[0,1,0]
    assert counts['unfiltered'][0].tolist()==[1,1,0]


def test_disjoint_tracks_and_anchor_clipping(tmp_path):
    p,ctx=panel([10000], ([(54010,54020),(54999,55001)],[(54020,54040),(55000,55001)]))
    windows,_,_=contact.geometry({'1':[(9500,10000,50000,55000)]},p,{'1':100000},ctx)
    rows=[('chr1',54000,54050,'a',1,'x'),('chr1',54999,55003,'b',1,'x')]
    counts,_=contact.scan(bed(tmp_path/'test.gz',rows),p,{'1':100000},ctx,['a','b'],windows)
    assert counts['growth'][0].tolist()==[1,1]
    assert counts['low'][0].tolist()==[1,0]
    assert not counts['paired'].any()
    with pytest.raises(ValueError):
        contact.scan(tmp_path/'test.gz',p,{'1':100000},ctx,['a'],windows)


def test_against_literal_base_sets_with_shared_promoters_and_mixed_resolutions():
    rng=np.random.default_rng(745)
    tss=[13000,13000,38000,40000,67000]
    tracks=[[(a,a+400) for a in range(0,100000,step)] for step in (1111,1281)]
    p,context=panel(tss,tracks)
    promoters=[set(range(c-1000,c+1001)) for c in tss]
    local=set.union(*promoters)
    access=[set().union(*(range(a,b) for a,b in layer)) for layer in tracks]
    windows=[]
    for i in range(len(tss)):
        for shifted in (False,True):
            for _ in range(4):
                a=int(rng.integers(0,87500))
                windows.append((a,a+int(rng.choice([5000,10000])),i,shifted))
    index=contact.index_windows(windows)
    bases=[set(range(a,b)) for a,b,_,_ in windows]
    for _ in range(90):
        lo=int(rng.integers(100000))
        hi=lo+int(rng.integers(1,2400))
        cluster=set(range(lo,hi))
        expected=set()
        for region,(_,_,i,shifted) in zip(bases,windows,strict=True):
            overlap=region&cluster
            if not overlap or cluster&promoters[i]:
                continue
            if not shifted and overlap&access[0]&access[1]:
                expected.add((i,'inclusive_paired'))
            if cluster&local:
                continue
            if overlap&access[0]&access[1]:
                expected.add((i,'shifted_paired' if shifted else 'paired'))
            if not shifted:
                expected.add((i,'unfiltered'))
                for label,bp in zip(['growth','low'],access,strict=True):
                    if overlap&bp:
                        expected.add((i,label))
        assert contact.matches(lo,hi,index,context['1'],p['tss0'])==expected

