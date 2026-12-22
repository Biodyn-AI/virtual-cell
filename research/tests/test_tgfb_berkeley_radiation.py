from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))


def test_primary_effect_equalizes_experiment_sizes_after_one_culture_omission():
    from score_tgfb_berkeley_radiation import gene_effects
    rows={"g":{"1_at":{"i11":0,"i12":10,"c11":5,"i21":10,"c21":20}}}
    comparisons=[(.5,["i11","i12"],["c11"]),(.5,["i21"],["c21"])]
    assert gene_effects(rows,comparisons)=={"g":5.}
    assert gene_effects(rows,[(.5,["i12"],["c11"]),comparisons[1]])["g"]==pytest.approx(2.5)


def test_interaction_is_combined_at_each_probe_before_taking_gene_median():
    from score_tgfb_berkeley_radiation import gene_effects
    rows={"g":{f"{i}_at":dict(ir=0,combined=x,sham=0,tgfb=y)
               for i,(x,y) in enumerate([(10,2),(0,0),(1,9)])}}
    assert gene_effects(rows,[(1,["ir"],["combined"]),(-1,["sham"],["tgfb"])])=={"g":0}
