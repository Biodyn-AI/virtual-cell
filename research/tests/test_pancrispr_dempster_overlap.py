import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))

from pancrispr_dempster_overlap import identity_keys, summarize


def test_stable_and_named_aliases_survive_format_changes():
    keys=identity_keys(names=['IARC/BL70; DA.U, A'],cosmic='905933.0',rrid='RRID:CVCL_1234')
    assert ('name','IARCBL70') in keys and ('name','DAU') in keys
    assert ('name','A') not in keys and ('cosmic','905933') in keys and ('rrid','CVCL_1234') in keys


def test_only_unique_names_can_establish_additional_alias_exposure():
    keys={('name','DUPLICATE'):{'A','B'},('sanger','SIDM3'):{'C'}}
    row=summarize('Z',[],keys,set(keys),{'A','C'})
    assert row['strong_identity']==['C'] and row['unique_name']==[]
    assert row['direct'] is False
