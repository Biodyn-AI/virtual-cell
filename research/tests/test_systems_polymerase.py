"""Synthetic tests for a genome-wide, repeatable nuclear time course."""
import numpy as np
import pytest

from scripts import systems_polymerase as p


def test_only_unique_previous_symbols_and_gene_identity():
    lookup = p.synonyms([('A','Past|B|Z'),('B','Z|Other'),('C','NotCoding')],['A','B'])
    assert lookup=={'A':'A','B':'B','Past':'A','Other':'B'}


def test_spliced_length_strand_and_subtraction():
    def row(sym,start,end,ac,exons,sign='-',chrom='chr1'):
        a,b = zip(*exons)
        return ['0',ac,chrom,sign,str(start),str(end),str(start),str(end),str(len(exons)),
                ','.join(map(str,a))+',',','.join(map(str,b))+',','0',sym]
    lines = [row('A',10000,30000,'NM_2',[(10000,10100),(29900,30000)]),
             row('A',9000,29000,'NM_1',[(9000,9500),(28900,29000)]),
             row('B',21500,22000,'NR_4',[(21500,22000)]),
             row('C',55000,60000,'NM_3',[(55000,58500)],'+','chr2')]
    mapped = p.windows(lines,{'A':'A','C':'C'},{'A':'1','C':'1'})
    assert set(mapped)=={'A'}
    rec = mapped['A']
    assert rec['accession']=='NM_1' and rec['strand']=='-'
    assert rec['promoter']==[(28700,29030)]
    assert rec['early_body']==[(19000,21500),(22000,27000)]
    assert rec['distal']==[(9000,19000)]
    assert rec['acetyl']==[(26000,32000)]


def test_distal_promoters_are_masked_and_short_windows_missing():
    def row(start,end,ac):
        return ['0',ac,'chrX','+',str(start),str(end),str(start),str(end),'1',
                str(start)+',',str(end)+',','0','A']
    rec = p.windows([row(100,10100,'NM_1'),row(5000,7100,'NM_2')],
                    {'A':'A'},{'A':'X'})['A']
    assert rec['early_body']==[(2100,4970),(5300,10100)]
    assert rec['full_body']==rec['early_body']
    assert rec['distal']==[]
    assert rec['acetyl']==[(0,3100)]


def test_tags_one_based_both_strands_boundary_and_multisegment():
    pieces = [(0,2,4),(1,3,7),(0,7,9)]
    # Genomic coordinates are 0-based indexes 1, 2, 3, 5 and 8.
    pos = np.array([3,4,2,6,9])
    counts = p.reduce_tags(pos,np.array([2.,3.,1.,1.,.5]),pieces,3)
    np.testing.assert_array_equal(counts,[5.5,4.,0.])
    with pytest.raises(ValueError):
        p.reduce_tags(np.zeros(5),np.ones(5),pieces,3)


def test_scaling_preserves_missing_and_observed_zero():
    x = np.array([[0.,0.,1.,3.],[np.nan]*4,[1.,1.,1.,1.]])
    y = p.effects(x,np.array([0,0,20,20]),np.ones(4))
    np.testing.assert_allclose(y[:,0],[np.log2(3),np.nan,0.],equal_nan=True)
    with pytest.raises(ValueError):
        p.effects(x,np.array([0,0,20,20]),np.zeros(4))


def test_disjoint_bins_use_all_libraries():
    bins = np.array([[20,40,20,40],[100,200,100,200],[80,40,10,40]],float)
    depth = np.array([15.,30.,15.,30.])
    scale,used = p.alternate(bins,depth)
    assert used==2
    np.testing.assert_allclose(scale,[1.e6,5.e5,1.e6,5.e5])
    with pytest.raises(ValueError):
        p.alternate(bins[2:],depth)


def test_archive_uses_interval_rows_and_verifies_library_totals(tmp_path,monkeypatch):
    import io
    import tarfile
    monkeypatch.setattr(p,'CHROMS',{'chr1'})
    def make(total):
        archive = tmp_path/'sample.tar.gz'
        with tarfile.open(archive,'w:gz') as f:
            for name,raw in [('tagInfo.txt','name\tUnique Positions\tTotal Tags\nchr1\t2\t'+str(total)+'\n'),
                             ('chr1.tags.tsv','\tchr1\t3\t0\t1.0\t10\n\tchr1\t4\t1\t2.0\t10\n')]:
                member = tarfile.TarInfo('folder/'+name)
                member.size = len(raw)
                f.addfile(member,io.BytesIO(raw.encode()))
        return archive
    groups = {'chr1':[(0,1,3),(1,3,7)]}
    counts,bins,depth = p.library(make(3),groups,2)
    np.testing.assert_array_equal(counts,[1,2])
    assert depth==3 and bins['chr1'][0]==3
    with pytest.raises(ValueError):
        p.library(make(4),groups,2)


def test_historical_counts_only_checked_on_matching_windows():
    region = dict(promoter=[(1,2)],early_body=[(4,5)],full_body=[(4,12)])
    new = np.array([[[1.,2.]],[[3.,4.]],[[5.,6.]]])
    old = {'G':dict(promoter=[1.,2.],early_body=[3.,4.],full_body=[5.,6.])}
    old_windows = {'G':{'intervals':region}}
    assert p.verify_counts(['G'],{'G':region},new,old_windows,old)==dict.fromkeys(p.POL[:3],1)
    old['G']['promoter'][0] = 7.
    with pytest.raises(AssertionError):
        p.verify_counts(['G'],{'G':region},new,old_windows,old)
