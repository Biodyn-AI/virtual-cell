from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from forecast_lyon_emt_state import emt_coordinate, shared_slope


def test_epithelial_loss_and_mesenchymal_gain_increase_the_observed_state():
    markers = {"CDH1":-2., "EPCAM":-1., "CDH2":3., "FN1":4.}
    assert emt_coordinate(markers) == 2.5
    assert emt_coordinate({g:-v for g,v in markers.items()}) == 0.


def test_two_independent_donors_must_agree_on_residual_direction():
    states = [np.array([1.,2.,3.]),np.array([.5,1.,1.5])]
    assert shared_slope(states,[states[0]*2, states[1]*3]) == pytest.approx(2)
    assert shared_slope(states,[-states[0],states[1]]) == 0.
    with pytest.raises(ValueError):
        shared_slope([states[0],np.zeros(3)],[states[0],states[1]])


def test_counting_sparse_cells_keeps_gene_order_and_physical_library_totals():
    from score_lyon_emt_state import sparse_totals
    counts,detected = sparse_totals(3,2,np.array([0,2,0,1]),np.array([3,5,7,11]),np.array([0,2,4]))
    assert counts.tolist() == [10,11,5] and detected.tolist() == [2,1,1]
    with pytest.raises(ValueError):
        sparse_totals(3,2,np.array([0,0]),np.array([1,1]),np.array([0,2,2]))


def test_multiplexing_tags_do_not_contribute_to_rna_library_size(tmp_path):
    h5py = pytest.importorskip("h5py")
    from score_lyon_emt_state import library
    path = tmp_path/"tiny.h5"
    with h5py.File(path,"w") as h:
        m = h.create_group("matrix")
        m["shape"] = [2,1]
        m["barcodes"] = [b"one"]
        m["data"],m["indices"],m["indptr"] = [17,500],[0,1],[0,2]
        f = m.create_group("features")
        f["id"] = [b"ENSG1",b"tag_A"]
        f["feature_type"] = [b"Gene Expression",b"Multiplexing Capture"]
    names,counts,cells,total_cells = library(path)
    assert names == ("ENSG1",) and counts.tolist() == [17] and cells.tolist() == [1] and total_cells == 1
