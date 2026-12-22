from hashlib import sha256
import json

import numpy as np
import pytest

from scripts.systems_proteostasis_issue import admitted, inventory, movement


def test_pinned_input_rejects_modified_file_and_parent(tmp_path):
    artifact = tmp_path/'signal'
    artifact.write_bytes(b'old')
    manifest = tmp_path/'issued.json'
    manifest.write_text(json.dumps({'files':{'signal':sha256(b'old').hexdigest()}}))
    pin = sha256(manifest.read_bytes()).hexdigest()
    assert inventory(tmp_path,pin,['signal'])=={'signal':artifact}
    with pytest.raises(ValueError):
        inventory(tmp_path,'0'*64,['signal'])
    artifact.write_bytes(b'new')
    with pytest.raises(ValueError):
        inventory(tmp_path,pin,['signal'])


def test_masked_signal_movement_and_resource_accounting():
    net = type('Net',(),dict(genes=['A','B','C','D'],nodes=['A','B','C'],clamps=[0],
               direct=np.array([True,False,True,False]),support=np.array([0,2,0,0]),
               w=np.ones(4)/4))
    moving = np.array([[0.,0.,0.,0.],[.001,.4,0.,-.8]])
    y = dict(precursor=moving,rna=moving,engaged=moving,protein=moving,
             activity=moving[:,1:],adaptation=moving[:,1:],free=1-.75*np.exp2(moving)@net.w)
    counts = movement(net,y)
    assert counts['changes']['activity']==1
    assert counts['changes']['adaptation']==2
    assert counts['changes']['rna']==2
    assert counts['states_moving']==11
    assert counts['rna_by_support']==dict(direct=0,peer=1,other=1)
    assert counts['protein_by_support']==counts['rna_by_support']
    assert counts['resource_discrepancy']<1e-14


def test_no_extra_measurements():
    for path in ('/tmp/score_only/GSE69822.npz','/d/score_only/E-MTAB-9881.npz',
                 '/data/GSE69822_RNA-Seq_Raw_Counts.txt.gz'):
        with pytest.raises(PermissionError):
            admitted('open',(path,))
    admitted('open',('/tmp/issued/metadata.npz',))
