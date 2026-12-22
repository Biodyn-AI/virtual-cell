from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from freeze_lincs_mek_inhibitors import registered_wells


def test_plate_identity_and_simultaneous_distinct_inhibitor_well_keys():
    names={'a':('PD-0325901','BRD-K49865102'),'b':('selumetinib','BRD-K57080016')}
    rows={'det_plate':['P']*3,'det_well':['A01','M01','E01'],'SM_Name':['DMSO','selumetinib','PD-0325901'],
          'SM_Dose':['-666','1','1'],'SM_Dose_Unit':['-666','um','um'],'SM_Time':['3']*3,'SM_Time_Unit':['h']*3,
          'SM_LINCS_ID':['DMSO','BRD-K57080016','BRD-K49865102'],'CL_Name':['MCF10A']*3}
    parent={'P':{'hours':3,'DMSO':['P:A01']}}
    got=registered_wells(rows,parent,names,[1.])
    assert got['a']['P']['drug']=={'1.0':'P:E01'} and got['b']['P']['drug']=={'1.0':'P:M01'}
    rows['SM_LINCS_ID'][2]='other'
    with pytest.raises(ValueError):
        registered_wells(rows,parent,names,[1.])
