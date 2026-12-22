import io
from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from extract_lincs_level3_wells import select_rows,match_measurement_probes


def line(identifier,mark,analyte,model,values):
    fields=[identifier,analyte,'12','dp52','LUA-12','epsilon','4609','MYC','MYC protein','1','1',mark,model,*values]
    return ('\t'.join(fields)+'\n').encode()


def test_selects_only_direct_landmark_from_same_gene_probe_rows():
    rows=[line('inferred','N','-666','mlr',['20','21','22']),
          line('measured','Y','Analyte 12','-666',['3','4','5'])]
    values,metadata,lm=select_rows(io.BytesIO(b''.join(rows)),2,3,{'4609':'MYC'},{'P:A01':0,'P:A03':2})
    assert values=={'4609':{'P:A01':3.,'P:A03':5.}}
    assert metadata['4609']['direct']['id']=='measured'
    assert metadata['4609']['alternatives'][0]['id']=='inferred'
    assert lm==1


def test_rejects_duplicate_landmarks_or_wrong_gene_symbol_and_trailing_rows():
    good=line('measured','Y','Analyte 12','-666',['3','4','5'])
    for body,n in [(good+good,2),(good.replace(b'\tMYC\t',b'\tMYCN\t'),1),(good+good,1)]:
        with pytest.raises(ValueError):
            select_rows(io.BytesIO(body),n,3,{'4609':'MYC'},{'P:A03':2})


def test_level2_probe_check_requires_same_physical_probe_and_handles_flag_encoding():
    row=dict(id='p1',pr_analyte_id='Analyte 11',pr_analyte_num='11',pr_bset_id='dp52',
             pr_lua_id='LUA-8',pr_pool_id='epsilon',pr_gene_id='4609',pr_gene_symbol='MYC',pr_is_lmark='Y')
    raw=dict(row,pr_is_lmark='1')
    assert match_measurement_probes({'4609':{'direct':row}},{'4609':raw})==['4609']
    with pytest.raises(ValueError):
        match_measurement_probes({'4609':{'direct':row}},{'4609':dict(raw,pr_lua_id='LUA-99')})
