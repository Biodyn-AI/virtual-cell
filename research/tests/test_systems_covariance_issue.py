from pathlib import Path
import numpy as np
import pytest
from scripts import systems_covariance_issue as issue


def test_626_roles_and_guard():
    assert issue.digest(issue.REPO/issue.FILES[0])==issue.PLAN
    assert issue.digest(issue.REPO/'scripts/systems_triangulation_issue.py')==issue.ISSUER
    for lab in ['Manchester','Weizmann','Kiselev']:
        train,held=issue.split(lab)
        assert sorted(train+held)==sorted(issue.LAB)
        assert {issue.LAB[k] for k in held}=={lab}
        assert {issue.LAB[k] for k in train}==set(issue.LAB.values())-{lab}
        check=issue.access(Path('/in'),Path('/raw'),Path('/out'),lab)
        for k in train+held:
            packet = 'manchester' if k=='E-MTAB-9881' else 'egf-reference'
            path='/in-'+packet+'/score_only/'+k+'.npz'
            if k in train:
                check('open',(path,))
            else:
                with pytest.raises(PermissionError):
                    check('open',(path,))
        for path in ['/in-cascade/Manchester/issued.json','/in-regulons/Weizmann/GSE33538.npz',
                     '/in-metrology/tables/GPL5188_VT.npz','/in-manchester/score_only/qc.json',
                     '/in-late-reference/score_only/GSE152409.npz','/raw/E-MTAB-5370/testing.csv']:
            with pytest.raises(PermissionError):
                check('open',(path,))
        if lab=='Kiselev':
            with pytest.raises(PermissionError):
                check('open',('/raw/matched/GSE69822/GSE69822_RNA-Seq_Raw_Counts.txt.gz',))


def test_primary_selection_and_application_of_gain():
    class Strict(dict):
        def __getitem__(self,key):
            assert key in ('genes','minutes','y')
            return super().__getitem__(key)
    g=np.array(['a','b'])
    t=np.array([30,90,180])
    y=np.array([[.1,.2,.3],[np.nan]*3])
    r=issue.primary(Strict(genes=g,minutes=t,y=y),g)
    np.testing.assert_array_equal(r[2],y)
    x=np.arange(6.).reshape(2,3)
    curves={'cov_transfer':x,'cov_unit':x}
    z=issue.project(curves,t,t[1:],np.array([2.,.5]))
    np.testing.assert_array_equal(z[0],x[:,1:]*np.array([[2.],[.5]]))
    np.testing.assert_array_equal(z[1],x[:,1:])
    with pytest.raises(ValueError):
        issue.project(curves,t,np.array([20,30]),np.ones(2))
