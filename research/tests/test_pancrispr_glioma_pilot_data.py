import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from openpyxl import Workbook
from pancrispr_glioma_pilot_data import partition, read_allowed, shortage


def test_hash_split_is_order_independent_and_disjoint():
    ids=['G'+str(i) for i in range(23)]
    train,held=partition(ids)
    assert len(train)==12 and len(held)==11 and not set(train)&set(held)
    assert partition(ids[::-1])==(train,held)


def test_disallowed_nonlandmark_cells_are_never_converted_or_returned(tmp_path):
    p=tmp_path/'protected.xlsx'
    workbook=Workbook()
    sheet=workbook.active
    for row in [['GENE','G1','G2'],['PILOT',3,2],['TARGET',1,'NEVER READ THIS']]:
        sheet.append(row)
    workbook.save(p)
    rows=read_allowed(p,sheet.title,{'PILOT':[2,3],'TARGET':[2]},1,1)
    assert rows=={'PILOT':{2:-3.,3:-2.},'TARGET':{2:-1.}}


def test_selected_genes_or_small_donor_counts_are_ineligible():
    assert shortage(31,83,True)
    assert shortage(19,83,False)
    assert shortage(30,19,False)
    assert not shortage(20,20,False)
