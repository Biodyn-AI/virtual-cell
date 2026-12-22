from pathlib import Path
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from quantify_myc_native_libraries import validate_physical_run


def test_native_sra_and_deposited_paired_run_must_describe_the_same_spots():
    i={'GSM':'GSM1','accession':'SRR2','experiment':'SRX3','total_source_spots':8}
    s={'GSM':'GSM1','SRX':'SRX3'}
    e={'run_accession':'SRR2','experiment_accession':'SRX3','library_layout':'PAIRED','read_count':'8'}
    assert validate_physical_run(i,s,e)==8
    with pytest.raises(ValueError):
        validate_physical_run(i,s,{**e,'read_count':'16'})
