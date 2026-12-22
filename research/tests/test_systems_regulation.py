import numpy as np
import pytest

from vhcell.systems_regulation import (assay_clocks, consensus_edges, protein_clocks,
                                        supported_half_time)


def test_complex_components_use_mean_conflicting_pairs_and_ambiguous_edges_drop():
    def row(source, target, sign):
        return dict(source='COMPLEX:P1_P2' if '_' in source else 'P1', target='P3',
                    source_genesymbol=source, target_genesymbol=target,
                    is_directed='True', consensus_direction='True',
                    consensus_stimulation=str(sign >= 0), consensus_inhibition=str(sign <= 0))
    symbols = {'JUN','FOS','MYC','EGR1'}
    records = [row('FOS_JUN','MYC',1), row('FOS_JUN','MYC',1), row('JUN','MYC',-1),
               row('MYC','FOS',0), row('MYC','EGR1',1), row('FOS_UNKNOWN','EGR1',-1),
               row('MYC','bad',1)]
    assert consensus_edges(records, symbols, True) == {('FOS','MYC'):.5, ('MYC','EGR1'):1.}
    assert consensus_edges(records, symbols, False) == {('JUN','MYC'):-1., ('MYC','EGR1'):1.}


def test_rna_loss_rejects_late_gains_and_replicate_disagreement():
    spike = np.ones((2,4))
    assert supported_half_time([80,80,40,40], spike) == pytest.approx(240.)
    assert supported_half_time([80,80,20,20], spike) == pytest.approx(120.)
    for counts in ([80,80,9,10],[80,80,76,15],[80,80,40,80],[80,80,81,40]):
        assert supported_half_time(counts, spike) is None
    spike[1, 2] = .25
    assert supported_half_time([80,80,40,40], spike) is None


def test_repeated_symbol_different_locus_and_mismatched_stable_ids_never_merge():
    def row(name, n):
        return ['chr1','2','22',name,'0','+','20','exon_sense','0','15',str(n),'0','0']
    tables = [[row('ENSG1.2/A', k), row('ENSG1.2/A', k), row('ENSG2.1/B', k),
               row('ENSG3.1/C', k), row('ENSG4.1/D', k)] for k in (40,40,20,20)]
    tables[1][2][3] = 'ENSG77.1/B'
    catalog = {g: ('ENSG'+str(i+1),'1') for i,g in enumerate('ABCD')}
    catalog['D'] = ('ENSG47','1')
    rates, spans = assay_clocks(tables, catalog, np.ones((2,4)))
    assert rates == {'C':pytest.approx(240.)}
    assert spans == {'C':20}


def test_protein_priors_require_both_coherent_fits_and_matching_unambiguous_accession():
    def fit(half):
        return [1,2,half/np.log(2),4,1,1,3,2,half,1,0,2,.98,1]
    ruler = [[0,'P'+g,12,'P'+g,g,1,10] for g in 'ABCD']
    ruler[3][3]='PD-2'
    pulse = [['P'+g,g,'description',*fit(6),*fit(24)] for g in 'ABCD']
    pulse[1][11] = 50
    pulse.append(pulse[2])
    clocks, demand = protein_clocks(ruler,pulse,set('ABCD'))
    assert clocks == {'A':pytest.approx(720.), 'D':pytest.approx(720.)}
    assert demand == {'A':pytest.approx(120/720)}
