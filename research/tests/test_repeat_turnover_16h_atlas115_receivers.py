import numpy as np
from repeat_turnover_16h_atlas115_receivers import pool_backbones, measure_groups


def test_repeated_fractions_or_charge_states_do_not_count_as_second_sequence():
    runs=[(['A','B'], ['AK','BK'], [.4,.8]), (['A','B','B'], ['AK','BK','BR'], [.6,.6,.3])]
    fraction,count=pool_backbones(['A','B','C'],runs)
    np.testing.assert_equal(count,[1,2,0])
    np.testing.assert_allclose(fraction,[np.nan,.5,np.nan],equal_nan=True)


def test_disjoint_or_ambiguous_maxquant_groups():
    cols=['Majority protein IDs','Gene names','Only identified by site','Reverse','Potential contaminant']
    for sample in ['T16_DMSO1','T16_DMSO2']:
        cols.extend(k+' '+sample for k in ('Unique peptides','Ratio H/L count','Ratio H/L','Intensity L','Intensity H'))
    lines=['P1\tAAA\t\t\t\t2\t2\t1\t2\t2\t1\t2\t2\t2\t2',
           'P1-2\tAAA\t\t\t\t2\t2\t3\t2\t2\t2\t2\t1\t2\t2',
           'P1;P2\tAAA\t\t\t\t4\t2\t3\t2\t2\t2\t2\t1\t2\t2']
    measured,accepted=measure_groups(['AAA','BBB'],cols,[s.encode() for s in lines],{'P1':'AAA','P1-2':'AAA','P2':'BBB'},{'AAA':['AAA']})
    np.testing.assert_allclose(measured,[[.375,.5],[np.nan,np.nan]],equal_nan=True)
    np.testing.assert_equal(accepted,[[2,1],[0,0]])


def test_checked_physical_stream_requires_the_registered_complete_bytes():
    from hashlib import sha256
    from io import BytesIO
    import pytest
    from repeat_turnover_16h_atlas115_colorado import CheckedStream
    raw=b'first and last'
    src=CheckedStream(BytesIO(raw),{'bytes':len(raw),'sha256':sha256(raw).hexdigest()})
    assert src.read(5)==b'first'
    src.finish()
    with pytest.raises(ValueError):
        CheckedStream(BytesIO(raw[:-1]),{'bytes':len(raw),'sha256':sha256(raw).hexdigest()}).finish()


def test_twenty_nonconsecutive_author_fraction_identifiers_and_complete_pairs():
    import pytest
    from repeat_turnover_16h_atlas115_colorado import physical_pairs
    native=[1,*range(13,31),32]
    entries=[dict(culture=c,fraction=n,kind=role) for c in ('a','b','c') for n in native for role in ('pep.xml','mzML.gz')]
    names,pairs=physical_pairs(entries)
    assert names==['a','b','c'] and len(pairs)==60
    with pytest.raises(ValueError):physical_pairs(entries[:-1])
