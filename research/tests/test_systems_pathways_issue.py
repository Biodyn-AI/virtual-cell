from scripts import systems_pathways_issue as issue
import pytest


def test_annotation_hash_before_parsing(tmp_path):
    (tmp_path/'ReactomePathways.gmt.zip').write_bytes(b'changed')
    with pytest.raises(ValueError,match='Reactome'):
        issue.checked_mapping(tmp_path,['TEST'])


def test_model_requires_unchanged_program_and_input():
    assert issue.digest(issue.REPO/issue.FILES[0])==issue.PLAN
    assert issue.LABELS=={'GSE33538':'Weizmann','GSE53405':'Weizmann','GSE69822':'Kiselev'}
    assert issue.NAMES[-1]=='path_consensus'
    assert len(set(issue.NAMES))==9


def test_unknown_receiver_is_rejected_before_io():
    with pytest.raises(ValueError,match='receiver'):
        issue.issue(None,None,None,None,'unknown')
