import sys
from pathlib import Path

import numpy as np
from openpyxl import Workbook

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_babraham_groups import early_groups


def test_only_early_columns_are_numeric_and_missing_channels_remain_missing(tmp_path):
    book = Workbook()
    sheet = book.active
    header = [
        "PG.ProteinGroups",
        "PG.Genes",
        "PG.ProteinDescriptions",
        "PG.ProteinNames",
    ]
    header += [
        f"[{i}] Human-{i:02d}_DIA.htrms.PG.MS{level}Channel{channel}"
        for level in [1, 2]
        for channel in [1, 2]
        for i in range(1, 16)
    ]
    sheet.append(header)
    for gene, protein, old, new in [
        ("GENE", "P001", 2, 3),
        ("GENE", "P002", 6, 2),
        ("AMB;GENE", "P003", 1, 1),
        ("MISSING", "P004", 4, 0),
    ]:
        row = [protein, gene, "", ""] + ["not an authorized numeric cell"] * 60
        for level in [1, 2]:
            for channel, value in [(1, old), (2, new)]:
                for i in [2, 7, 12]:
                    row[
                        header.index(
                            f"[{i}] Human-{i:02d}_DIA.htrms.PG.MS{level}Channel{channel}"
                        )
                    ] = value if i == 2 else None
        sheet.append(row)
    path = tmp_path / "human.xlsx"
    book.save(path)
    sources, summary = early_groups(
        path,
        header,
        {"A": "Human-02_DIA.raw", "B": "Human-07_DIA.raw", "C": "Human-12_DIA.raw"},
        {"GENE", "MISSING", "AMB"},
    )
    assert sources["gene"].tolist() == ["GENE"]
    assert sources["ms2_old"][0, 0] == np.median([2 / 5, 6 / 8])
    assert np.isnan(sources["ms2_old"][0, 1:]).all()
    assert summary["unambiguous_input_rows"] == 3
