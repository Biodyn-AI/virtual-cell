from pathlib import Path
import sys
import numpy as np
from openpyxl import Workbook

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from repeat_adipocyte_rna_protein import kinetic, select_columns, normalize, locus


def test_select_columns_and_resolve_groups(tmp_path):
    w=Workbook();s=w.active;s.title='primary';s.append(['Gene','Early','Sealed']);s.append(['A',2.,'HELD'])
    p=tmp_path/'table.xlsx';w.save(p)
    assert list(select_columns(p,'primary',[0,1],2))==[['A','2']]
    assert locus('A;ALT',{'A':['A'],'ALT':['A']})=='A'
    assert locus('A;B',{'A':['A'],'B':['B']}) is None


def test_first_order_kinetics_and_sample_offsets():
    start=np.array([0.,1.]);rna=np.array([1.,2.])
    np.testing.assert_allclose(kinetic(start,rna,0,1.,1.,0.),start)
    np.testing.assert_allclose(kinetic(start,rna,np.log(2),1.,1.,0.),np.log2(1.5*2**start))
    a=np.array([[10.,14.,8.],[20.,24.,18.]])
    np.testing.assert_equal(normalize(a),[[-5.,-5.,-5.],[5.,5.,5.]])
