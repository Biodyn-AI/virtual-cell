import csv
import io
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from native_rna_coverage import planned_fold, map_count_rows, group_summary


def test_fold_names_unobservable_baseline_or_control_and_retains_zero_treated():
    assert planned_fold(0.,0.,0.) == (None,'initial_RNA_below_resolution')
    assert planned_fold(1.,0.,2.) == (None,'control_RNA_below_resolution')
    assert planned_fold(1.,.5,0.) == (None,'treated_RNA_below_resolution')
    assert planned_fold(1.,.5,2.) == (4.,None)
    with pytest.raises(ValueError):
        planned_fold(1.,-1.,2.)


def test_identifier_and_symbol_must_both_be_unique_and_agree():
    csv_rows = list(csv.reader(io.StringIO('E1.3,A,1\nE2.1,B,2\nE3,B,3\nE5,Y,5\n')))
    matches = map_count_rows(csv_rows,{'A':'E1','B':'E2','C':'E4','Z':'E5'})
    assert matches['A']==(csv_rows[0],None)
    assert matches['B']==(None,'ambiguous_gene_symbol')
    assert matches['C']==(None,'model_gene_absent_from_counts')
    assert matches['Z']==(None,'count_identifier_symbol_disagreement')


def test_score_counts_effectively_flat_and_material_forecasts_separately():
    scored={'A':dict(observed_log2=1.,predicted_log2={'selected':1e-9,'mixed_promoters':.5}),
            'B':dict(observed_log2=.8,predicted_log2={'selected':0.,'mixed_promoters':-.05})}
    s=group_summary(scored, ['A','B'])
    assert s['no_change_mae']==.9
    assert s['models']['selected']['nonflat_genes']==0
    assert s['models']['mixed_promoters']['nonflat_genes']==2
    assert s['models']['mixed_promoters']['abs_log2_above_0p1_genes']==1
    assert s['models']['mixed_promoters']['mae']==pytest.approx(.675)


def test_id_version_removal_keeps_par_y_identity():
    rows=[['ENSG1.12','X','1.75'],['ENSG1.12_PAR_Y','Y','0.2']]
    assert map_count_rows(rows,{'X':'ENSG1'})['X']==(rows[0],None)
