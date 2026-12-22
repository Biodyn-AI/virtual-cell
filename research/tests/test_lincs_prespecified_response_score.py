from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from score_lincs_prespecified_responses import evaluate


def test_closest_matching_dose_uses_same_plate_vehicles_and_reports_every_replicate():
    design=dict(hours=[24],doses_uM=[.37,1.11],gene_to_entrez={'MYC':'4609'},
                plates={str(i):dict(hours=24,drug={'0.37':f'lo{i}','1.11':f'hi{i}'},DMSO=[f'v{i}']) for i in range(3)})
    intensities={'4609':{w:val for i in range(3) for w,val in [(f'lo{i}',6+i),(f'hi{i}',4+i),(f'v{i}',5+i)]}}
    curves={'24':{str(d):{'log2_vs_untreated':{'MYC':{'constant':0.,'model':-1.}}} for d in design['doses_uM']}}
    scored=evaluate(design,intensities,curves,{'MYC':['MYC']},3)
    assert scored['windows']['24h_1.11uM']['MYC']['mae']=={'constant':1.,'model':0.}
    assert len(scored['plates'])==3 and scored['windows']['24h']['MYC']['mae']['model']==1.
    with pytest.raises(ValueError):
        evaluate(design,intensities,curves,{'MYC':['MYC']},2)
