"""Input and release boundary checks for 606."""
import gzip
from pathlib import Path
import numpy as np
import pytest
from scripts.systems_context_issue import authenticate, read_gene_table, confirm_growth, summarize


def test_reject_input_before_parsing(tmp_path):
    folder = Path(tmp_path)
    (folder/'wrong').write_bytes(b'wrong')
    with pytest.raises(ValueError,match='wrong'):
        authenticate(folder, {'wrong':'a'*64})


def test_matrix_header_and_manifest(tmp_path):
    path = tmp_path/'input.gz'
    with gzip.open(path,'wt') as out:
        out.write('x,ENSEMBL.Gene.ID,Name.x,MCF10A.FS.RPKM.RNA,reads,total\n')
        out.write('1,X,A,0,10,20\n')
    assert read_gene_table(path,'RNA',1)==[('X','A','0')]
    with pytest.raises(ValueError):
        read_gene_table(path,'RPF',1)
    with pytest.raises(ValueError):
        read_gene_table(path,'RNA',2)
    with pytest.raises(ValueError):
        confirm_growth(path)


def test_change_counts_are_per_gene():
    values = np.array([[0.,0.,0.],[.001,.01,.01],[.001,.02,.01]])
    summary = summarize(values,values)
    assert summary['changed']==2
    assert summary['max_abs']==.02
    assert summary['max_delta']==0
    np.testing.assert_array_equal(summary['mean_by_minute'],values.mean(axis=1))



def test_context_coverage_serializable(tmp_path, monkeypatch):
    import json
    from scripts import systems_context_issue as mod

    class Member:
        size = 766024
        def isfile(self):
            return True

    class Archive:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def getmembers(self):
            return [Member()]
        def extractfile(self, member):
            import io
            return io.BytesIO(b'accession,gene,cn\nA1,A,22\n'+b'MISS,M,10\n'*12232)

    monkeypatch.setattr(mod.tarfile,'open',lambda path:Archive())
    monkeypatch.setattr(mod,'confirm_growth',lambda path:None)
    monkeypatch.setattr(mod,'read_gene_table',lambda path,kind:[('A0','A',12)])
    features,coverage = mod.read_context(tmp_path,tmp_path,{'A':('A0',{'A1'})},['A'])
    np.testing.assert_array_equal(features,[[1.,1.,1.]])
    assert json.loads(json.dumps(coverage))['rna']['mapped']==1
