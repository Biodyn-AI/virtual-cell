"""XLSX registration guards do not import the private Excel engine."""
import importlib.util
from pathlib import Path
import pytest
import vhcell
ROOT=Path(vhcell.__file__).resolve().parents[2]
SPEC=importlib.util.spec_from_file_location('xlsx_driver',ROOT/'scripts/check_isosplicer_xlsx.py')
a=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(a)


def plan():
    return {'schema_version':1,'status':'FROZEN_FOR_REVIEW_NOT_EXECUTED','input_sha256':{'fixture':'a'*64},
        'limits':dict(a.LIMITS),'source_sha256':a.SOURCE_SHA,'gene_sha256':a.GENE_SHA,'topology_sha256':a.TOPOLOGY_SHA,
        'wheel_sha256':dict(a.WHEELS),'actual_read_excel_calls':2,'native_engine_authorized':False}


def test_exact_two_read_table_only_registration():a.validate_plan(plan())


@pytest.mark.parametrize('key',['limits','source_sha256','gene_sha256','topology_sha256','wheel_sha256','actual_read_excel_calls','native_engine_authorized'])
def test_no_silent_source_engine_or_execution_scope_change(key):
    p=plan()
    if key.endswith('sha256') and key!='wheel_sha256':p[key]='0'*64
    elif key=='limits':p[key]['extra']=1
    elif key=='wheel_sha256':p[key]['extra']='0'*64
    elif key=='actual_read_excel_calls':p[key]=1
    else:p[key]=True
    with pytest.raises(ValueError):a.validate_plan(p)


def test_private_pure_python_zip_imports_restore_path_without_install(tmp_path,monkeypatch):
    import sys,zipfile
    for name in ['openpyxl','et_xmlfile']:monkeypatch.delitem(sys.modules,name,raising=False)
    wheels={}
    for archive_name,module,release in [('wheel_openpyxl.wheel','openpyxl','3.1.5'),('wheel_et-xmlfile.wheel','et_xmlfile','2.0.0')]:
        p=tmp_path/archive_name
        with zipfile.ZipFile(p,'w') as z:z.writestr(module+'/__init__.py',"__version__ = '"+release+"'\n")
        wheels[str(p)]='unused-by-import-only-fixture'
    monkeypatch.setattr(a,'WHEELS',wheels);before=list(sys.path)
    try:
        paths=a.private_excel_imports()
        assert paths['openpyxl'].startswith(str(tmp_path/'wheel_openpyxl.wheel')+'/')
        assert paths['et_xmlfile'].startswith(str(tmp_path/'wheel_et-xmlfile.wheel')+'/')
        assert sys.path==before
    finally:
        for name in ['openpyxl','et_xmlfile']:sys.modules.pop(name,None)


def test_package_failure_retains_rejection_and_reauthenticates(tmp_path,monkeypatch):
    import json
    monkeypatch.setattr(a,'ROOT',tmp_path);monkeypatch.setattr(a,'PRIVATE',tmp_path/'private')
    monkeypatch.setattr(a,'DEPENDENCIES',['fixture']);monkeypatch.setattr(a,'authenticate',lambda pins:None)
    monkeypatch.setattr(a,'usage',lambda:{'project_path_visible_bytes':1,'filesystem_free_bytes':2**31})
    monkeypatch.setattr(a.os,'sched_getaffinity',lambda _: {0},raising=False)
    monkeypatch.setattr(a.os,'sched_setaffinity',lambda *args:None,raising=False)
    monkeypatch.setattr(a.resource,'setrlimit',lambda *args:None)
    def fail():raise ValueError('Synthetic package provenance failure')
    monkeypatch.setattr(a,'private_excel_imports',fail)
    p=plan();p['input_sha256']={'fixture':'a'*64};p['packages']={}
    (tmp_path/'plan.json').write_text(json.dumps(p))
    with pytest.raises(ValueError,match='Synthetic'):a.run('plan.json','b'*64,'fresh')
    failure=json.loads((tmp_path/'fresh/failure.json').read_text())
    assert failure['passed'] is False and failure['input_and_protocol_hashes_match_after_failure'] is True
    assert failure['private_workbook'] is None
