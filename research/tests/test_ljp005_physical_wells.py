from pathlib import Path
import sys

import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from extract_ljp005_wells import columns_for


def test_unregistered_vehicle_plate_and_extra_wells_cannot_enter_analysis():
    plates={'x':{'p':{'hours':3,'drug':{'1.11':'p:B'},'DMSO':['p:A']}}}
    meta={'det_plate':['p','q','p'],'det_well':['B','A','A'],'SM_Name':['x','DMSO','DMSO'],
          'CL_Name':['MCF10A']*3,'SM_Time':['3']*3,'SM_Time_Unit':['h']*3,'SM_Dose':['1.11','-666','-666'],
          'SM_Dose_Unit':['um','-666','-666'],'SM_LINCS_ID':['BRD-X','DMSO','DMSO']}
    assert columns_for(meta,plates,{'x':'BRD-X'})=={'p:B':0,'p:A':2}
    meta['SM_Dose'][0]='0.37'
    with pytest.raises(ValueError):
        columns_for(meta,plates,{'x':'BRD-X'})
