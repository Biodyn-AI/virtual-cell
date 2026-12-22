import io
import numpy as np
from repeat_p27_endpoints import selected_table, selected_pixels


def test_table_converts_only_selected_total_p27_and_preserves_order():
    csv = io.StringIO(',cellline,WellID,condition,Int_Intg_p27_nuc,Int_Intg_pp27_nuc,AreaShape_Area_nuc\n1,A,3,control,forbidden,12,2\n2,A,3,control,14,999,2\n3,A,3,control,,999,7\n')
    observed = selected_table(csv, ['A/3/3', 'A/3/2'])
    np.testing.assert_equal(observed, [np.nan, 7.])


def test_native_readout_uses_exact_ids_without_accumulating_other_nuclei():
    labels = np.array([[0,1,1],[2,2,3]])
    signal = np.array([[99,1,3],[40,80,7]])
    np.testing.assert_equal(selected_pixels(labels, signal, [3,1]), [7,2])
