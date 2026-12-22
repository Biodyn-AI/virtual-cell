import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from review_rna_gain_magnitude import summarize_magnitude


def test_missing_studies_do_not_supply_votes_and_strict_thresholds_exclude_ties():
    values={'A':{'s1':.05,'s2':.051,'s3':-.07},'B':{'s1':.06}}
    r=summarize_magnitude(values,.05)
    assert r['at_least']['1']==['A','B']
    assert r['at_least']['2']==[]
    assert r['decreases_in_accuracy']['A']==['s3']
