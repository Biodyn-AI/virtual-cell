import pytest
from scripts.systems_fusion_score import (PAPERS, PINS, NOMINEES, MEASUREMENT, REFERENCE, RNA,
                                          scopes, checked_roles, EXTRAS, SERIES, EXTERNAL)


@pytest.mark.parametrize('lab',['Manchester','Weizmann','Kiselev'])
@pytest.mark.parametrize('family',['636'])
def test_whole_program_exclusion_and_frozen_models(family,lab):
    assert set(PINS)==set(PAPERS)=={'626','627','633','635','636'}
    assert NOMINEES==['fusion_response']
    assert sum(n for _,n in PAPERS.values())==87
    key,n = PAPERS[family]
    sources = sorted(k for k in SERIES if SERIES[k]!=lab)
    held = sorted(set(SERIES)-set(sources))
    names = [key]+[key[:4]+str(i) for i in range(n-1)]
    record = dict(sources=sources,receiver=lab,held=held,input=RNA,outputs=dict.fromkeys(held),
        contexts=EXTRAS,references=REFERENCE,nominee=key,models=names,
        count_source='GSE69822' if 'GSE69822' in sources else None,
        manchester=MEASUREMENT if EXTERNAL in sources else None,
        manchester_array='y' if EXTERNAL in sources else None)
    checked_roles(record,lab,family,n)
    for wrong in (dict(contexts={}),dict(held=held[:-1]),dict(sources=sources+[held[0]]),dict(models=names[::-1][1:]),
                  dict(nominee=names[-1]),dict(manchester_array='nt1'),dict(receiver='unknown')):
        with pytest.raises(ValueError):
            checked_roles({**record,**wrong},lab,family,n)


def test_separate_same_annotation_set_and_all_prior_forecasts():
    labels = ['prior']+[f'shared_{i}' for i in range(71)]+[f'fusion_{i}' for i in range(16)]
    groups = scopes('Kiselev',labels,87)
    assert groups==dict(context=labels[-16:],matched=labels[1:],expanded=labels)
    assert scopes('Manchester_counts',labels,87)==dict(expanded=labels)
