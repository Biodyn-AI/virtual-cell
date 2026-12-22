"""Synthetic checks of 609 technical contrasts and sampling uncertainty."""
import numpy as np
import pytest

from scripts.systems_metrology import (
    check_groups, count_matrix, measurements, probe_effect, sample_layout, unique_count_genes,
)


def test_group_order_exon_switch_and_checks():
    ids,titles,sources = sample_layout('GPL5188')
    submitted = sources[:10]*2
    filenames = [f'{ids[i]}_SR20070419HEX{i+1:02d}.CEL' for i in range(10)]
    filenames += [f'{ids[10+i]}_{brand}_{suffix}.CEL'
                  for i,(brand,suffix) in enumerate((brand,suffix)
                  for brand in ('ambion','stratagene') for suffix in ('A1','A2','A3','K1','K2'))]
    meta = dict(geo_accession=[ids], title=[titles], source_name_ch1=[submitted],
                platform_id=[['GPL5188']*20], characteristics_ch1=[
                    submitted,['catalog no. '+('6050' if 'Brain' in s else '740000') for s in submitted]],
                description=[['plier-gcbg-sketch']*20],supplementary_file=[filenames])
    actual = check_groups('GPL5188',meta,['ID_REF',*ids])
    assert actual[0][0]=='GSM327360' and actual[0][5]=='GSM327375'
    assert actual[1][0]=='GSM327365' and actual[1][5]=='GSM327370'
    with pytest.raises(ValueError):
        check_groups('GPL5188',meta,['ID_REF',*ids[::-1]])
    for field in ('title','platform_id','source_name_ch1','characteristics_ch1','supplementary_file'):
        wrong = {**meta,field:[['wrong']*20]}
        with pytest.raises(ValueError):
            check_groups('GPL5188',wrong,['ID_REF',*ids])


def test_count_identities_and_sources():
    ids = ['ERCC1','A','old','B','bad']
    assert unique_count_genes(ids,{'ERCC1':'ERCC1','old':'A','A':'A','B':'B'})=={'ERCC1':'ERCC1','B':'B'}
    head = [f'{arm}_{k}' for arm in 'AB' for k in range(1,6)]
    rows = [[x]+[str(i)]*10 for x,i in [('ERCC-00001',9),('ERCC1',4),('A',1),('B',0),('no_feature',65)]]
    keys,counts,factors,stats = count_matrix(head,rows)
    assert keys==['ERCC1','A','B'] and stats['normalization_genes']==2
    assert stats['spikes']==stats['htseq']==1
    np.testing.assert_array_equal(factors,1.)
    np.testing.assert_array_equal(counts[:,0],[4.,1.,0.])
    with pytest.raises(ValueError):
        count_matrix(head[::-1],rows)
    with pytest.raises(ValueError):
        count_matrix(head,rows+[rows[1]])


def test_reference_scale_changes_contrast():
    values = np.array([[[1.,3.],[1.,1.]],[[0.,0.],[1.,1.]]])
    np.testing.assert_allclose(probe_effect(values,True),[-1.,1.])
    np.testing.assert_allclose(probe_effect(values,False),[-1.,np.nan],equal_nan=True)
    values[0,0,1] = 7.
    assert probe_effect(values,True)[0]==-3.
    assert probe_effect(values,False)[0]==-2.


def test_median_of_contrasts_and_independent_deletions():
    values = np.array([[[2.,2.,4.],[1.,2.,3.]],[[1.,1.,1.],[5.,7.,6.]],[[10.,10.,10.],[20.,10.,20.]]])
    out = measurements(values,np.array([0,2,3]),False)
    expect = np.log2(values[:,1].mean(1)/values[:,0].mean(1))
    np.testing.assert_allclose(out['log2fc'],[np.mean(expect[:2]),expect[2]])
    assert not np.isclose(out['log2fc'][0],np.diff(out['log2_mean'][0])[0])
    jack = np.zeros((2,3))
    for arm in range(2):
        for j in range(3):
            means = [np.mean(np.delete(y,j,axis=1) if i==arm else y,axis=1)
                     for i,y in enumerate((values[:2,0],values[:2,1]))]
            jack[arm,j] = np.median(np.log2(means[1]/means[0]))
    np.testing.assert_allclose(out['jackknife'][0],jack)
    np.testing.assert_allclose(out['technical_var'][0],2./3*np.sum((jack-jack.mean(1)[:,None])**2))


def test_undefined_deletion_and_paired_day():
    y = np.array([[[0.,0.,0.,1.],[2.,2.,2.,2.]]])
    out = measurements(y,np.array([0,1]),False,blocks=True)
    assert out['log2fc'][0]==3. and np.isnan(out['technical_var'][0])
    assert not out['stable_support'][0] and np.isnan(out['block_var'][0])
    log = measurements(y,np.array([0,1]),True,blocks=True)
    assert log['log2fc'][0]==1.75 and log['block_var'][0]==.0625
    np.testing.assert_array_equal(log['values'],np.exp2(y))
    np.testing.assert_allclose(log['technical_var'][0],np.var(y[0,0],ddof=1)/4)



def test_packet_retains_probe_identity_and_distinct_hgnc(tmp_path):
    from scripts.systems_metrology import emit
    index = {'A':('HGNC:1','ENSG1'),'B':('HGNC:2','ENSG2')}
    mapping = {'p1':'A','p2':'A','p3':'B'}
    samples = np.array([['U1','U2'],['B1','B2']])
    raw = np.array([[[1.,2.],[3.,5.]],[[4.,6.],[6.,8.]],[[1.,1.],[2.,2.]]])
    stats = emit(tmp_path,'test',samples,['p2','p3','p1'],mapping,index,raw,False)
    assert stats['genes']==2
    with np.load(tmp_path/'test.npz') as f:
        assert f['genes'].tolist()==['A','B']
        assert f['hgnc_id'].tolist()==['HGNC:1','HGNC:2']
        np.testing.assert_array_equal(f['offsets'],[0,2,3])
        np.testing.assert_array_equal(f['probe_values'],raw[[2,0,1]])
    with pytest.raises(ValueError):
        emit(tmp_path,'invalid',samples,['p2','p3','p1'],mapping,{'A':index['A'],'B':index['A']},raw,False)
