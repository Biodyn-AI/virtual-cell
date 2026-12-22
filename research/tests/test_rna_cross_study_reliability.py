from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from audit_rna_cross_study_reliability import supported


def test_missing_cohorts_and_ties_cannot_create_support():
    assert supported([.02,.04,.01,-.001])
    assert supported([.02,.04,.02,.01,-.001])
    assert not supported([.1,.2,.3])
    assert not supported([.02,.03,-.01,-.04])
    assert not supported([.002,.003,.004,.005])
