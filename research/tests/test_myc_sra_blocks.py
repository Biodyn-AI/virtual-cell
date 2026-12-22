from io import BytesIO
from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from sample_myc_sra_blocks import intervals,write_mates


def test_intervals_are_identical_in_depth_and_represent_every_eighth():
    spans=intervals(8000,8,100)
    assert spans[0]==(451,550) and spans[-1]==(7451,7550)
    assert all(b-a+1==100 for a,b in spans)
    with pytest.raises(ValueError):
        intervals(60,8,100)


def test_technical_spot_numbers_and_mates_cannot_silently_swap():
    fastq=b'@SRR1.101/1\nAC\n+\nII\n@SRR1.101/2\nGT\n+\nII\n'
    a,b=BytesIO(),BytesIO()
    write_mates(BytesIO(fastq),(a,b),'SRR1',101,101)
    assert a.getvalue().startswith(b'@SRR1.101/1') and b'GT' in b.getvalue()
    with pytest.raises(ValueError):
        write_mates(BytesIO(fastq),(a,b),'SRR1',102,102)
