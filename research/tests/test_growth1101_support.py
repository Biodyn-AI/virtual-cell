import pandas as pd
from scripts import growth1101_support as audit


def test_partition_sparsity_and_center_sparsity_need_not_coincide():
    records = pd.DataFrame(dict(pair=list('AAAABBC'),line=list('uvwxuuv')))
    seen = records.iloc[[0,4,5,6]]
    rows = audit.summarize(records,seen)
    assert rows['one_record']['pairs']==2
    assert rows['one_record']['full_singletons']==1
    assert rows['one_record']['other_records']==3
    assert rows['one_line']['pairs']==3
    assert rows['two_to_nineteen']['pairs']==1
    assert rows['twenty_or_more']['pairs']==0


def test_fully_excluded_pairs_are_counted_separately():
    rows = pd.DataFrame(dict(pair=list('AAAABBC'),line=list('uvwxuuv')))
    excluded = audit.excluded(rows,rows.iloc[:2],rows.iloc[-1:])
    assert excluded==dict(pairs=1,records=2)
