"""Registration/source guards are metadata-only; no source model execution."""
import importlib.util
from pathlib import Path

import pytest
import vhcell

ROOT=Path(vhcell.__file__).resolve().parents[2]
SPEC=importlib.util.spec_from_file_location('topology_driver',ROOT/'scripts/check_isosplicer_topology.py')
driver=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(driver)


def plan():
    return {'schema_version':1,'status':'FROZEN_FOR_REVIEW_NOT_EXECUTED',
            'source_sha256':driver.SOURCE_SHA256,'gene_sha256':driver.GENE_SHA256,
            'limits':dict(driver.LIMITS),'input_sha256':{'fixture':'a'*64},
            'actual_Excel_IO_authorized':False,'native_engine_authorized':False}


def test_exact_table_only_registration():
    driver.validate_plan(plan())


@pytest.mark.parametrize('field',['source_sha256','gene_sha256','limits','actual_Excel_IO_authorized','native_engine_authorized'])
def test_weakened_registration_is_rejected(field):
    registered=plan()
    if field.endswith('sha256'):registered[field]='0'*64
    elif field=='limits':registered[field]['retained_output_bytes']+=1
    else:registered[field]=True
    with pytest.raises(ValueError):driver.validate_plan(registered)
