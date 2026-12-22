import json
import pytest

from scripts.repeat_citrate_search import summarize


def metadata(name,context='in vivo',source='human kidney'):
    return {'factors':f'Factor:{context} | Sample source:{source}', 'raw_data':name+'.raw',
            'local_sample_id':'private-tag'}


def test_only_exact_unique_matches_in_both_lists():
    listing = 'a/private-tag.raw\na/private-tag.mzML\nb/private-tag2.raw\nc/stray.mzML'
    rows = [metadata('private-tag'),metadata('private-tag2','WIT 10mins','human ccRCC')]
    counts = summarize(rows,listing)
    assert counts['rows']==2 and counts['both']==1
    assert counts['human']==2 and counts['human_both']==1
    assert counts['human_counts']=={'in vivo':{'kidney':1},'WIT 10mins':{'ccRCC':1}}
    assert 'private-tag' not in json.dumps(counts)


def test_separate_species_and_no_donor_inference():
    rows = [metadata('first'),metadata('second','in vivo','mouse ccRCC')]
    counts = summarize(rows,'first.mzML\nfirst.raw\nsecond.raw\nsecond.mzML')
    assert counts['human_both']==1 and counts['both']==2 and 'donors' not in counts


def test_reject_ambiguous_names_or_unknown_group():
    with pytest.raises(ValueError):
        summarize([metadata('a')],'a.raw\nother/a.raw\na.mzML')
    with pytest.raises(ValueError):
        summarize([metadata('a'),metadata('a')],'a.raw\na.mzML')
    with pytest.raises(ValueError):
        summarize([metadata('a','an unidentified label')],'a.raw\na.mzML')
