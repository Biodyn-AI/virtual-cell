import pytest
from scripts.systems_waves_score import (PAPERS, PINS, NOMINEES, MEASUREMENT, REFERENCE, RNA,
                                          checked_roles, SERIES, EXTERNAL)


@pytest.mark.parametrize('lab',['Manchester','Weizmann','Kiselev'])
@pytest.mark.parametrize('family',['633','635'])
def test_whole_program_exclusion_and_frozen_models(family,lab):
    assert set(PINS)==set(PAPERS)=={'626','627','633','635'}
    assert NOMINEES==['pulse_response','cov_transfer']
    assert sum(n for _,n in PAPERS.values())==71
    key,n = PAPERS[family]
    sources = sorted(k for k in SERIES if SERIES[k]!=lab)
    held = sorted(set(SERIES)-set(sources))
    names = [key]+[key[:4]+str(i) for i in range(n-1)]
    record = dict(sources=sources,receiver=lab,held=held,input=RNA,outputs=dict.fromkeys(held),
        references=REFERENCE,nominee=key,models=names,
        count_source='GSE69822' if 'GSE69822' in sources else None,
        manchester=MEASUREMENT if EXTERNAL in sources else None,
        manchester_array='y' if EXTERNAL in sources else None)
    checked_roles(record,lab,family,n)
    for wrong in (dict(held=held[:-1]),dict(sources=sources+[held[0]]),dict(models=names[::-1][1:]),
                  dict(nominee=names[-1]),dict(manchester_array='nt1'),dict(receiver='unknown')):
        with pytest.raises(ValueError):
            checked_roles({**record,**wrong},lab,family,n)
