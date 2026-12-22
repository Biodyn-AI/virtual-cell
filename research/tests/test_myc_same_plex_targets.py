from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_tmt_enrollment_excludes_duplicate_genes_multiple_accessions_missing_clocks_and_decoys():
    from review_myc_same_plex_targets import eligible_proteins
    rows = pd.DataFrame({"Index":["A","B","B","C","D","E","rev_Z"],"ProteinID":["P1","P2","P3","P4;P5","P6","P7","P8"],
        "NumberPSM":[6,12,12,14,4,2,9],"pbs_1hr":[2]*7,"egf_1hr":[1]*7,
        "pbs_24hr":[4]*7,"egf_24hr":[8,8,8,8,0,8,8]})
    assert eligible_proteins(rows,3).index.to_list() == ["A"]
    assert eligible_proteins(rows,7).empty


def test_cell_cycle_filter_operates_on_both_directions_by_exact_symbol():
    from review_myc_same_plex_targets import without_cycle
    assert without_cycle({"up":["ABC","ABCD","X"],"down":["F","Y"]},{"ABC","Y"}) == {"up":["ABCD","X"],"down":["F"]}
