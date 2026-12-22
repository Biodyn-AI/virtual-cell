from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from summarize_chodosh_rna_replication import update_evidence

def test_one_receiving_study_is_one_vote_and_prior_gate_uses_only_original_studies():
    prior={'a':{'s1':{'gain':.3},'s2':{'gain':.4}},'b':{},'c':{'s1':{'gain':.5}}}
    summary=update_evidence(prior,{'a':.7,'b':.4},{'a':.5,'b':.1},1e-6)
    assert summary['replicated']['2']==['a'] and summary['replicated']['3']==['a']
    assert summary['tested_genes']==3 and summary['held_chodosh']['admitted']==['a']
    assert summary['held_chodosh']['gated_mae']==.45
