from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from review_hif_osm_phase_mixture import composition_shift


def test_phase_mixture_changes_only_when_gene_abundance_depends_on_phase():
    counts=np.array([10,30,60])
    cells=np.array([10,10,10])
    weights=np.array([.1,.4,.5])
    reference=np.array([.7,.2,.1])
    assert abs(composition_shift(counts,cells,counts+.5,weights,reference))<1e-12
    assert composition_shift(counts,cells,np.ones(3),weights,reference)>0
    assert abs(composition_shift(counts,cells,np.ones(3),weights,weights))<1e-12
