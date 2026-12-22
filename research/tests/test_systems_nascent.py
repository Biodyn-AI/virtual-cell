"""Annotation, sample identity and time-local jackknife checks for study 693."""
import io
import numpy as np
import pytest

from scripts.systems_nascent import (
    summarize, classify, core_symbol, channels, load_signal, sample_groups, annotation)


def test_core_assignments_have_one_name():
    assert core_symbol(b'a // A /// b // A')=='A'
    assert core_symbol(b'a // A /// b // B') is None
    assert core_symbol(b'---') is None
    assert core_symbol(b'a // A /// b') is None


def test_constitutive_exon_or_intron_either_strand():
    model = [('A','+',0,100,((0,10),(80,100)))]
    assert classify(20,30,'A','+',False,model)==(1,.25)
    assert classify(80,90,'A','+',True,model)==(0,.85)
    assert classify(10,80,'A','+',False,model)==(1,.45)
    assert classify(80,90,'A','+',False,model) is None
    assert classify(20,30,'A','-',True,model) is None
    assert classify(9,12,'A','+',True,model) is None
    reverse=[('A','-',0,100,((0,10),(80,100)))]
    assert classify(20,30,'A','-',True,reverse)==(1,.75)
    for conflict in [('B','+',0,100,()),('A','-',0,100,()),('A','+',25,100,()),
                     ('A','+',0,100,((20,30),)),('','+',0,100,())]:
        assert classify(20,30,'A','+',False,model+[conflict]) is None


def test_aggregate_medians_independent_control_uncertainty():
    x = np.arange(4*7*3,dtype=float).reshape(4,7,3)+10.
    x[0,1] *= 3.
    typical,variance,mad,omit,control = summarize(x)
    mean = x.mean(axis=-1)
    reference = np.log2(mean/mean[:,:1])
    np.testing.assert_allclose(typical,np.median(reference,0))
    np.testing.assert_allclose(mad,np.median(abs(reference-typical),axis=0))
    assert typical[0]==variance[0]==mad[0]==0
    for t in range(1,7):
        a,b = [],[]
        for j in range(3):
            reduced = np.delete(x,j,2).mean(axis=-1)
            a.append(np.median(np.log2(reduced[:,t]/mean[:,0])))
            b.append(np.median(np.log2(mean[:,t]/reduced[:,0])))
        np.testing.assert_allclose(omit[t],a)
        np.testing.assert_allclose(control[t],b)
        np.testing.assert_allclose(variance[t],2*(np.var(a)+np.var(b)))
    with pytest.raises(ValueError):
        summarize(x-8.)


def test_position_split_requires_four_introns_and_does_not_reclassify_rejected_probes():
    probes=dict(gene_index=np.array([0]*8+[1]*3),channel=np.array([0]*4+[1]*7),
                fraction=np.array([0.1]*4+[.2,.3,.5,.7,.1,.2,.3]),
                intensity=np.full((11,7,3),20.))
    probes['intensity'][0,1,1]=8.
    counts=channels(probes,2)
    np.testing.assert_array_equal(counts['retained'],[[3,0],[4,3],[2,3],[2,0]])
    np.testing.assert_array_equal(np.isfinite(counts['log2fc'][:,:,0]),[[0,0],[1,0],[1,0],[1,0]])
    assert counts['log2fc'][3,0,1]==0


def series(title='valid',duplicate=False):
    samples,_,_,names=sample_groups('GSE24391')
    if title!='valid':
        names[5]=title
    rows = [('!Sample_geo_accession',samples),('!Sample_title',names),
            ('!Sample_platform_id',['GPL5188']*21)]
    stream = [key+'\t'+'\t'.join(reversed(values)) for key,values in rows]
    stream.extend(['!series_matrix_table_begin','ID_REF\t'+'\t'.join(reversed(samples))])
    stream+=['"125"\t'+'\t'.join(str(i) for i in range(21))]*(2 if duplicate else 1)
    stream+=['!series_matrix_table_end']
    return io.BytesIO(('\n'.join(stream)+'\n').encode())


def test_signal_uses_verified_accessions_not_file_order():
    got=load_signal(series(),np.array([125]))
    np.testing.assert_equal(got[0].flatten(),np.arange(21)[::-1])
    for unreadable in [series(title='misassigned'),series(duplicate=True)]:
        with pytest.raises(ValueError):
            load_signal(unreadable,np.array([125]))
    with pytest.raises(ValueError):
        load_signal(series(),np.array([126]))


def test_annotation_rejects_mixed_cluster_and_geometry():
    raw = [(1,'1','+',1,6,9,4,'core','A'),(2,'1','+',21,25,9,4,'full',''),
           (3,'1','+',1,6,8,4,'core','A'),(4,'1','+',1,6,8,4,'core','OTHER'),
           (5,'1','+',31,35,8,4,'full',''),(6,'1','+',21,25,9,3,'full',''),
           (7,'2','+',1,6,9,4,'core','A')]
    transcripts = {('chr1',0):[('A','+',0,100,((0,10),(80,100)))]}
    mapped=annotation(raw,dict(A=(4,'1')),transcripts)
    assert mapped['pid'].tolist()==[1,2]
    assert mapped['channel'].tolist()==[0,1]
    assert mapped['left'].tolist()==[0,20]
    assert mapped['right'].tolist()==[6,25]
    np.testing.assert_allclose(mapped['fraction'],[.03,.225])


def test_absent_probe_is_missing_even_if_other_identifiers_load():
    observed=load_signal(series(),np.array([124,125,126]),allow_absent=True)
    assert np.isnan(observed[[0,2]]).all()
    assert np.isfinite(observed[1]).all()
    with pytest.raises(ValueError):
        load_signal(series(),np.array([126]),allow_absent=True)
    with pytest.raises(ValueError):
        load_signal(series(duplicate=True),np.array([124,125]),allow_absent=True)
