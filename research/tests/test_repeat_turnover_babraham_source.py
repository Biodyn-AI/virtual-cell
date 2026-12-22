import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_babraham_source import human_runs


def test_chronology_comes_from_the_human_block_only():
    lines = [
        "col_data <- mouse_t$columnNo",
        "if(col_data[i] == 2) {",
        "time <- 3",
        'replicate <- "A"',
        "}",
        "col_data <- human_t$columnNo",
    ]
    for index in range(15):
        lines.extend(
            [
                f"if(col_data[i] == {index + 1}) {{",
                f"time <- {[0, 6, 24, 48, 96][index % 5]}",
                f'replicate <- "{chr(65 + index // 5)}"',
                "}",
            ]
        )
    program = "\n".join(lines)
    runs = human_runs(program)
    assert runs["6"] == {
        "A": "Human-02_DIA.raw",
        "B": "Human-07_DIA.raw",
        "C": "Human-12_DIA.raw",
    }
    assert runs["24"]["C"] == "Human-13_DIA.raw"
    with pytest.raises(ValueError):
        human_runs(program.replace("time <- 96", "time <- 24", 1))
