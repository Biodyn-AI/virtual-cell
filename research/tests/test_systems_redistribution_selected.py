"""Study 809. Test the new rule against archived technical labels only."""
from copy import deepcopy
import json

import pytest

from scripts import systems_redistribution_selected as review


@pytest.fixture(scope='module')
def packet():
    original = json.loads(review.checked(review.previous.ROOT/'issued/issued.json',review.PRIOR))
    return original['sites'],*review.previous.provenance(review.previous.ROOT)


def test_diagnostics_cannot_replace_the_original_decision(packet):
    original,sources,roster = packet
    sites = review.restrict(original,sources,roster)
    assert original['NYU']['samples']==[]
    for name,start,n in [('NYU',5,8),('MontrealC',30,12),('MontrealD',42,12)]:
        row = sites[name]
        assert row['status']=='ready'
        assert row['original_status']==('unresolved' if name=='NYU' else 'ready')
        assert sorted(row['selected_columns'].values())==list(range(start,start+n))
        assert len(row['samples'])==n
        labels = next(iter(row['files'].values()))['header']
        assert sorted(row['excluded_columns']+row['annotations']+list(row['selected_columns'].values()))==list(range(len(labels)))
    assert sites['NYU']['excluded_columns']==[1,2,3,4]
    assert sites['MontrealC']['files']==sites['MontrealD']['files']


@pytest.mark.parametrize('bad',['accepted','missing','disguised','extra','annotations','altered','transposed',
                                'duplicate','omitted','wrong_treatment','wrong_input','wrong_source','batch',
                                'experiment','run','index','alias','title','repeated_id','url','label','reranked'])
def test_reject_mismatches(packet,bad):
    original,sources,roster = deepcopy(packet)
    ny,montreal = original['NYU'],original['MontrealD']
    control = ny['selected_mapping'][0]
    treated = montreal['samples'][-1]
    description = sources['Montreal']['samples'][treated['gsm']]
    note = next(iter(ny['files'].values()))
    if bad=='accepted':
        ny['status']='ready'
    if bad=='missing':
        ny['unmatched_columns'].pop()
    if bad=='disguised':
        ny['samples']=ny['selected_mapping']
    if bad=='extra':
        note['header'][3]='New column'
    if bad=='annotations':
        ny['annotations'].append(1)
    if bad=='altered':
        note['header'][control['column']]='Alien'
    if bad=='transposed':
        treated['column']-=1
    if bad=='duplicate':
        montreal['samples'].append(treated)
    if bad=='omitted':
        ny['selected_mapping'].pop()
    if bad=='wrong_treatment':
        description['Sample_treatment_protocol_ch1']=['48h']
    if bad=='wrong_input':
        control['fraction']='poly' if control['fraction']=='input' else 'input'
    if bad=='wrong_source':
        description['Sample_source_name_ch1']=['A375']
    if bad=='batch':
        description['Sample_characteristics_ch1'][-1]='batch: C'
    if bad=='experiment':
        treated['experiment']=control['experiment']
    if bad=='run':
        treated['run']=control['run']
    if bad=='index':
        roster[0]['rep']=2
    if bad=='alias':
        treated['alias']=control['alias']
    if bad=='title':
        control['title']=treated['title']
    if bad=='repeated_id':
        roster[0]['gsm']=roster[1]['gsm']
    if bad=='url':
        note['url']+='?other'
    if bad=='label':
        control['label']='XXX'
    if bad=='reranked':
        ny['all_columns'][control['gsm']]=3
    with pytest.raises(ValueError):
        review.restrict(original,sources,roster)
