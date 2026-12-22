from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from score_lipid_checkpoint_rna import paired


def test_only_matched_replicates_enter_the_normalized_inhibition_contrast():
    indices={('C75',3,1):0,('DMSO',3,1):3,('C75',3,2):4,('DMSO',3,2):1,('C75',3,3):2,('DMSO',3,3):5}
    v=paired([20,10,40,20,20,20],[1,1,2,1,1,2],indices,'C75',3)
    assert v['replicates']==pytest.approx([0.,1.,1.]) and v['mean']==pytest.approx(2/3) and v['eligible']
