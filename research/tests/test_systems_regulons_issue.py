from pathlib import Path
import pytest
from scripts import systems_regulons_issue as issue


def test_roles_and_access():
    assert issue.digest(issue.REPO/issue.FILES[0])==issue.PLAN
    for lab in ['Manchester','Kiselev','Weizmann']:
        train,held = issue.split(lab)
        assert len(train)+len(held)==4
        assert {issue.PROGRAMS[s] for s in train}==set(issue.PROGRAMS.values())-{lab}
        check=issue.access(Path('/rna'),Path('/extra'),Path('/man'),Path('/ref'),Path('/wt'),lab)
        for series in train:
            folder='/man' if series==issue.MANCHESTER else '/rna'
            check('open',(folder+'/score_only/'+series+'.npz',))
        check('open',('/extra/score_only/GSE14987.npz',))
        blocked=['/extra/score_only/GSE282654.npz','/ref/tables/GPL5188_VT.npz',
                 '/man/score_only/qc.json','/old/2026-11-19-gupta-nuclear/whole-libraries/value.tsv.gz']
        if lab=='Kiselev':
            blocked.append('/wt/matched/GSE69822/GSE69822_RNA-Seq_Raw_Counts.txt.gz')
        for series in held:
            base='/man' if series==issue.MANCHESTER else '/rna'
            blocked.append(base+'/score_only/'+series+'.npz')
        for path in blocked:
            with pytest.raises(PermissionError):
                check('open',(path,))
    with pytest.raises(ValueError):
        issue.split('Other')


def test_manchester_hash_before_use(tmp_path):
    (tmp_path/'score_only').mkdir()
    (tmp_path/'score_only/E-MTAB-9881.npz').write_bytes(b'changed')
    with pytest.raises(ValueError,match='Manchester'):
        issue.manchester(tmp_path,['TEST'])
