from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from audit_zeisel_exon_detection import detected_curves


def test_baseline_and_all_replicates_required_for_each_clock_and_fixed_panel():
    signals={'a':[9.]*3+[18.]*3+[36.]*3,'b':[10.]*3+[20.]*3+[40.]*3,
             'c':[8.]*3+[100.]*6,'d':[10.]*3+[80.]*6}
    pvals={g:[0.]*9 for g in signals}
    pvals['b'][8]=.03
    pvals['d'][2]=.03
    actual=detected_curves(signals,pvals,[.01]*9,[0,30,60])
    assert actual['sets_by_minute']==[['a','b'],['a','b'],['a']]
    assert actual['endpoint_log2']==[0.,1.,2.] and actual['fixed_log2']==[0.,1.,2.]
    assert actual['fixed_sets']==['a']


def test_missing_background_estimate_stays_missing():
    report=detected_curves({'a':[9]*6},{'a':[0]*6},[None,.01,.01,.01,.01,.01],[0,30])
    assert report['endpoint_log2']==[None,None] and report['fixed_sets']==[]
