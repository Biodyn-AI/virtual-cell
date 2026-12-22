from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from assess_myc_archs4_mixture import supported


def test_counts_and_tpm_support_must_hold_in_every_biological_library():
    tpm={'v':{'a':2.,'b':1.3},'t':{'a':3.,'b':2.}}
    counts={'v':{'a':25,'b':19},'t':{'a':100,'b':130}}
    assert supported(tpm,counts,['v','t'],20)==['a']
    assert supported(tpm,counts,['v','t'],0)==['a','b']
