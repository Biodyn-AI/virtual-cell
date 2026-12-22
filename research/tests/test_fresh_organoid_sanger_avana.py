import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from fresh_organoid_sanger_avana import exact_avana


def test_exact_library_model_and_condition_are_required():
    row={'sid':'SID1','sp':'SP1','cell':'name','tissue':'brain','broad_family':['A','B']}
    screen={'ModelID':{'av2':'A','av1':'A','ky':'A','derived':'B','treated':'A'},'Library':{'av2':'Avana','av1':'Avana','ky':'KY','derived':'Avana','treated':'Avana'}}
    for key,value in [('QCStatus','PASS'),('CanInclude','True'),('ScreenType','2DS')]:screen[key]=dict.fromkeys(screen['ModelID'],value)
    screen['ModelConditionID']={x:x for x in screen['ModelID']}
    conditions={'PrescreenTreatmentDrug':{'treated':'agent'},'AnchorDrug':{}}
    out=exact_avana([row],{'SID1':{'BROAD_ID':'A'}},{'A':'SID1','B':'SID2'},{},screen,conditions,set(screen['ModelID']))
    assert [(r['sp'],r['screen'],r['broad']) for r in out]==[('SP1','av1','A')]
    assert exact_avana([row],{'SID1':{'BROAD_ID':'A'}},{'A':'different'},{},screen,conditions,set(screen['ModelID']))==[]


def test_original_api_blocks_are_rekeyed_and_checked(tmp_path):
    import gzip,hashlib,json
    from fresh_organoid_sanger_avana import response_matrix
    blob=gzip.compress(json.dumps({'2':{'c':2.,'b':5.},'1':{'b':9.,'c':8.}}).encode());(tmp_path/'data.json.gz').write_bytes(blob)
    (tmp_path/'requests.json').write_text(json.dumps({'samples':['b','c'],'blocks':[{'name':'data.json.gz','sha256':hashlib.sha256(blob).hexdigest()}]}))
    frame=response_matrix(tmp_path,{'Two':'2','One':'1'})
    assert frame.loc['Two','b']==5 and frame.loc['One','c']==8


def test_independent_remote_source_requires_seal_and_checks_labels(tmp_path,monkeypatch):
    import io,json,numpy as np,pytest
    import fresh_organoid_sanger_avana_source as audit
    roster={'development':[{'screen':'a'},{'screen':'b'}],'primary':[{'screen':'held'}],'genes':{'G1':'1','G2':'2'}}
    (tmp_path/'roster_seal.json').write_text(json.dumps(roster))
    np.savez(tmp_path/'inputs.npz',genes=['G1','G2'],train_y=[[1.,4.],[3.,5.]])
    seen=[]
    def respond(request,timeout):
        q=json.loads(request.data);seen.append(q);return io.BytesIO(json.dumps({'2':{'a':4.,'b':5.},'1':{'b':3.,'a':1.}}).encode())
    monkeypatch.setattr(audit,'urlopen',respond)
    with pytest.raises(ValueError,match='sealed'):audit.verify(tmp_path,'primary')
    audit.verify(tmp_path,'development')
    assert len(seen)==1 and seen[0]['samples']==['b','a'] and seen[0]['features']==['2','1']
    assert json.loads((tmp_path/'source_replay_development.json').read_text())['exact_values']==4


def test_residual_scoring_removes_reference_strength_and_shared_gene_offsets():
    import numpy as np
    from fresh_organoid_sanger_avana_residual import deviations
    reference=np.array([-2.,-.3,0.,.4,1.]);y=np.vstack([reference,2*reference+.8,-reference-.5])
    np.testing.assert_allclose(deviations(y,reference),0,atol=1e-12)
    influence=np.array([1.,-.1,.2,0.,.9]);y[0]+=influence;y[1]-=influence
    residual=deviations(y,reference)
    assert np.abs(residual).max()>.1;np.testing.assert_allclose(residual.mean(0),0,atol=1e-12)
