from pathlib import Path
import numpy as np
import pytest
from scripts import systems_fusion_issue as issue


def test_permission_split_and_guard():
    assert issue.split('Weizmann')==(['E-MTAB-9881','GSE69822'],['GSE33538','GSE53405'])
    assert issue.split('Manchester')==(['GSE33538','GSE53405','GSE69822'],['E-MTAB-9881'])
    assert issue.split('Kiselev')==(['E-MTAB-9881','GSE33538','GSE53405'],['GSE69822'])
    for lab in ['Weizmann','Manchester','Kiselev']:
        hook=issue.access(Path('/inputs'),Path('/raw'),Path('/out'),lab)
        include,excluded=issue.split(lab)
        for key in include:
            study='manchester' if key==issue.M else 'egf-reference'
            hook('open',(f'/inputs-{study}/score_only/{key}.npz',))
        for key in excluded:
            study='manchester' if key==issue.M else 'egf-reference'
            with pytest.raises(PermissionError):
                hook('open',(f'/inputs-{study}/score_only/{key}.npz',))
        for file in ('/else/score_only/GSE14987.npz','/inputs-cascade/Kiselev/GSE69822.npz',
                     '/inputs-transfer/Kiselev/issued.json','/inputs-metrology/tables/GPL5188_VT.npz',
                     '/inputs-late-reference/score_only/GSE282654.npz','/raw/E-MTAB-5370/y.tsv'):
            with pytest.raises(PermissionError):
                hook('open',(file,))
        hook('open',('/inputs-late-reference/score_only/GSE14987.npz',))
        if lab=='Kiselev':
            with pytest.raises(PermissionError):
                hook('open',('/raw/matched/GSE69822/GSE69822_RNA-Seq_Raw_Counts.txt.gz',))
    with pytest.raises(ValueError):
        issue.split('unknown')


def test_manchester_packet_only_opens_three_fields():
    class Strict(dict):
        def __getitem__(self,k):
            assert k in {'y','minutes','genes'}
            return super().__getitem__(k)
    genes=np.array(['A','B'])
    x=Strict(genes=genes,minutes=np.array([30,90,180]),y=np.array([[0.,1.,0.],[np.nan]*3]))
    result=issue.primary(x,genes)
    np.testing.assert_equal(result[2],x['y'])
    x['y'][0,1]=np.nan
    with pytest.raises(ValueError):
        issue.primary(x,genes)
    with pytest.raises(ValueError):
        issue.primary(x,genes[::-1])


def test_only_sealed_extras_can_be_opened():
    hook = issue.access(Path('/inputs'),Path('/raw'),Path('/out'),'Kiselev')
    for key in ('chromatin/issued/priors.npz','stability/issued_v2/stability.npz'):
        hook('open',('/inputs-'+key,))
    for key in ('chromatin/issued/stability.npz','stability/issued/stability.npz',
                'pulse/Kiselev/GSE69822.npz','stability/issued_v2/other.npz'):
        with pytest.raises(PermissionError):
            hook('open',('/inputs-'+key,))
