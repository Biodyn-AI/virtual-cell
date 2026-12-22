import gzip

import numpy as np
import pandas as pd

from repeat_rna_splicing_source import gene_id, project_utrecht_layer, calibration_gene


def test_stable_ids_and_one_global_assignment_across_replicates():
    assert gene_id("ENSG00000000003.15") == "ENSG00000000003"
    assert gene_id("ERCC-001") is None
    assert calibration_gene("ENSG00000000003.15") == calibration_gene("ENSG00000000003")


def test_four_hour_projection_skips_unselected_genes_before_numeric_conversion(
    tmp_path,
):
    p = tmp_path / "raw.csv.gz"
    with gzip.open(p, "wt") as f:
        f.write(
            "Gene_Id,A,B,C\nENSG00000000003,2,3,HIDDEN\nENSG00000000004,5,SEALED,HIDDEN\n"
        )
    meta = pd.DataFrame(
        {"condition": ["Chase_0", "Chase_240", "Pulse_120"], "plate": ["p", "p", "p"]},
        index=["A", "B", "C"],
    )
    out = project_utrecht_layer(p, meta, "Chase_240", {"ENSG00000000003"})
    assert out.index.tolist() == ["ENSG00000000003"]
    np.testing.assert_array_equal(out["p"], [3])


def test_boston_sparse_four_hour_reader_never_decodes_other_gene_values(tmp_path):
    import h5py
    from repeat_rna_splicing_source import boston_counts

    with h5py.File(tmp_path / "source.h5", "w") as h:
        layer = h.create_group("layers/sl_TC")
        layer.attrs["shape"] = (3, 3)
        layer["indptr"] = [0, 1, 1, 4]
        layer["indices"] = [2, 0, 1, 2]
        layer["data"] = [b"11", b"UNOPENED", b"UNOPENED", b"7"]
        native = boston_counts(h, "sl_TC", [False, False, True], np.array([0, 0, 1]))
        np.testing.assert_array_equal(native, [[0, 0], [0, 0], [11, 7]])
