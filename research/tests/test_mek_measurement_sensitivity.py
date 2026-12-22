from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from review_lincs_mek_measurements import aggregate_raw, matched_wells


def test_landmark_centering_precedes_aggregation_by_plate():
    spec={'gene_to_entrez':{'G':'9'},'hours':[3],'doses_uM':[1.],
          'plates':{'A':{'hours':3},'B':{'hours':3}}}
    rows={p:{'1.0':{'centered_log2_vs_vehicle':{'9':v},'raw_log2_vs_vehicle':{'9':x}}}
          for p,v,x in [('A',1.,2.),('B',3.,7.)]}
    assert aggregate_raw(spec,rows,'centered_log2_vs_vehicle')['G'][3,1.] == 2
    assert aggregate_raw(spec,rows,'raw_log2_vs_vehicle')['G'][3,1.] == 4.5
    del rows['A']['1.0']['centered_log2_vs_vehicle']['9']
    with pytest.raises(ValueError,match='Incomplete'):
        aggregate_raw(spec,rows,'centered_log2_vs_vehicle')


def test_matched_well_bridge_keeps_absence_distinct_from_later_qc():
    assert matched_wells({'a','b','c'},{'b':{'qc_pass':'0'},'c':{'qc_pass':'1'}})==({'a'},{'b'})
    with pytest.raises(ValueError):
        matched_wells({'c'},{'c':{'qc_pass':'unknown'}})
