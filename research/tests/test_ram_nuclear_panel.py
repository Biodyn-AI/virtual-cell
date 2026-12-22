from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from forecast_ram_protein_panel import select_nuclear_pools


def test_nuclear_moieties_sum_each_native_component_with_stoichiometry():
    rows=[{'':'A','Fos':'1','Jun':'0'},{'':'A_B','Fos':'1','Jun':'2'},{'':'C','Fos':'1','Jun':'0'}]
    groups=select_nuclear_pools(rows,{'A':'Nucleus','A_B':'Nucleus','C':'Cytoplasm'})
    assert groups['cFos']=={'A':1.,'A_B':1.} and groups['cJun']=={'A_B':2.}
    with pytest.raises(ValueError):
        select_nuclear_pools([{'':'A','Fos':'1','Jun':'0'}],{'A':'Nucleus'})


def test_separate_pair_effects_require_matching_day_and_dose():
    from score_ram_protein_panel import paired_two_four
    obs={(10.,16.,2.):{1:-2.,2:-1.},(10.,16.,4.):{1:-1.,3:-.8},
         (1.,16.,2.):{2:-3.},(1.,16.,4.):{2:-2.5},(0.,16.,2.):{1:-2.},(0.,16.,4.):{1:-1.}}
    assert paired_two_four(obs)=={(1,10.):1.,(2,1.):.5}
