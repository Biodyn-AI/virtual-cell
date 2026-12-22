from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from score_tgfb_polish_native import direct_libraries, fold_and_omissions


def test_direct_day_and_control_selection_counts_mates_once_and_rejects_mislabeled_cultures():
    rows = []
    for day in range(7):
        for replicate in (1, 2, 3):
            name = f"MCF10A_TGF_{str(day)+'d' if day else 'Ctr'}_{replicate}"
            stimulus = "treated with TGFβ1 (10ng/ml)" if day or replicate != 1 else "untreated"
            for mate in (1, 2):
                prefix = name.rsplit("_",1)[0] + str(replicate)
                rows.append({"Source Name":name,"Assay Name":name,"Scan Name":f"{prefix}_{mate}.fastq.gz",
                             "Comment[ENA_RUN]":f"run{day}{replicate}","Characteristics[replicate]":str(replicate),
                             "Characteristics[cell line]":"MCF10A","Factor Value[time]":str(day),
                             "Factor Value[stimulus]":stimulus,"Unit[time unit]":"day"})
    rows.append({"Source Name":"MCF10A_BE_6d_1"})
    libraries = direct_libraries(rows)
    assert len(libraries) == 21
    assert list(libraries)[:3] == [f"MCF10A_TGF_Ctr_{i}" for i in (1,2,3)]
    rows[0]["Factor Value[time]"] = "6"
    with pytest.raises(ValueError):
        direct_libraries(rows)


def test_independent_arm_means_and_all_nine_replicate_omissions():
    control = np.array([2.,4.,8.])
    treated = np.array([1.,5.,3.])
    fold, omissions = fold_and_omissions(control, treated)
    assert fold == pytest.approx(np.log2(3.5/(14/3+.5)))
    assert len(omissions) == 9
    assert omissions[0] == pytest.approx(np.log2(4.5/6.5))
    assert omissions[-1] == pytest.approx(0.)
