import numpy as np
import pytest
from scipy.stats import nbinom

from vhcell.systems_estradiol import (
    aggregate, build, kinetics, polysome, signals, transcripts,
)


def hah(measured="1\t2\t4"):
    return ["Chr\tStart\tEnd\tStr\tRefSeqID\tGeneSymbol\tVEH\tE2_10m\tE2_40m\tE2_160m",
            f"chr1\t1\t9\t+\tNM_1\tA\t{measured}\tIGNORE",
            "chr1\t2\t12\t+\tNM_2\tA\t3\t6\t8\tIGNORE"]


def test_exact_support_conflicts_and_transcript_collapse():
    lines = hah()
    lines += [lines[1].replace('NM_1\tA',f'NM_{i}\t{gene}') for i,gene in
              [(3,'B'),(4,'C'),(5,'D'),(5,'D'),(6,'E'),(7,'F')]]
    lines += [lines[1].replace('NM_1\tA','NM_8\tB').replace('chr1','chr2'),
              lines[1].replace('NM_1\tA','NM_9\tC').replace('+','-'),
              lines[1].replace('NM_1\tA','NR_10\tG')]
    records = list(transcripts(lines, 'hah'))
    use = aggregate(records, list("ABCDEFG"), list("1111121"), [False]*4+[True,False,False])
    assert use['ids'] == ['NM_1 NM_2']+['']*6
    np.testing.assert_array_equal(use['values'][0], [2,4,6])
    np.testing.assert_array_equal(use['span'],[9]+[0]*6)
    assert use['counts']['conflict_genes'] == 3


def test_wang_keeps_pair_contrasts_and_no_tamoxifen():
    head = ['Gene ID (cmd=x)', 'chr','start','end','strand','_','_','Copies in Genome','Symbol']+['_']*6
    head += [f'm_{k}_UCSC_hg19/ RPKM' for k in ('Veh1','Veh2','E2_1','E2_2','TAM_1')]
    row = ['NM_83','chrM','2','133','-','_','_','1','X']+['_']*6+['1','3','2','4','NA']
    second = ['NM_84']+row[1:7]+['2']+row[8:]
    use = aggregate(list(transcripts(['\t'.join(i) for i in [head,row,second]],'wang')),
                    ['X'],['MT'],[False])
    assert use['ids']==['NM_83']
    np.testing.assert_array_equal(use['values'][0],[1,3,2,4])
    w = signals(np.array([[1.,3.,2.,4.],[1,1,1,1],[0.,0.,0.,0.]]))
    assert w['offset'] == pytest.approx(.15)
    assert w['log'][0,0]==pytest.approx(.5*np.log2(3.15/2.15))
    assert w['log'][0,1]==pytest.approx(.5*np.log2(2.15/1.15))
    assert w['log'][0,2]==pytest.approx(.5*np.log2(4.15/3.15))
    assert not w['support'][-1]
    assert (w['log'][-1]==0).all()


@pytest.mark.parametrize('bad', ['nan\t2\t3', '0\t0\t0','-1\t2\t3'])
def test_bad_row_cannot_influence_gene(bad):
    use = aggregate(list(transcripts(hah(bad),'hah')), ['A'], ['1'], [False])
    assert use['ids']==['NM_2']


def test_bounds_and_rest():
    late=np.array([0.,0.,1.])
    state=kinetics(late,late,np.array([0.,.1,70.]),np.array([15.,240.,1440.]),5.)
    for k in ('P','M','A'):
        np.testing.assert_allclose(state[k],1,rtol=1e-14)
    np.testing.assert_allclose(state['Y'],state['basal_young'],rtol=1e-14)
    x=np.array([.25,1.,2.,4.,5.,30.])
    np.testing.assert_allclose(polysome(x),nbinom.sf(1,2,2/(2+x)),atol=2e-15)


def test_capacity_and_maturation():
    hahv=np.array([[1.,4.,5.],[1.,1.,1.],[1.,1.,1.],[0.,0.,0.]])
    wang=np.array([[1.,1.,4.,6.],[1.,1.,1.,1.],[1.,1.,1.,1.],[0.,0.,0.,0.]])
    d=build(hahv,wang,np.full(4,1600.),np.full(4,45.),np.array([1.,2.,3.,4.]))
    assert d['A'][0]<d['M'][0] and d['M'][0]>1
    assert 0<d['free'][0]<1 and d['raw'][3]<0
    assert np.median(d['recruitment'])==pytest.approx(0,abs=1e-14)
    np.testing.assert_allclose(d['free']*(.25+.75*np.average(d['A'],weights=d['loading'])),1.)
    np.testing.assert_allclose(d['M'],d['Y']+(1-d['basal_young'])*d['A'])
    assert d['unconstrained'][0]<0 and d['early'][3]==0 and d['late'][3]==0
    np.testing.assert_allclose(d['unconstrained'][1:],0,atol=1e-14)
