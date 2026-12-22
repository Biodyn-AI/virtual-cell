"""Synthetic, independently shuffled sample grids for study 834."""
import pytest

from scripts import systems_polysome_complete as complete
from scripts import systems_polysome_stress as first


def fixture(site):
    samples = {}
    for key,(group,title,_) in first.design(site).items():
        samples[key] = dict(group=list(group) if group else None,title=title,experiment='SRX'+key[3:],
                            run='SRR'+key[3:],biosample='SAMN'+key[3:])
    headers = ['GeneID',*sorted(samples)]
    if site=='NCI':
        headers.remove('GSM2480997')
    return dict(header=headers,samples=samples,replicates=first.SITES[site][-1],eligible=site=='Indiana')


def aliases(entry):
    rows = []
    for j,(key,sample) in enumerate(entry['samples'].items()):
        alias = 'D056T'+str(10+j)
        rows.append(dict(gsm=key,experiment=sample['experiment'],run=sample['run'],biosample=sample['biosample'],
                         files=[alias+'.R1.fastq.gz',alias+'.R2.fastq.gz']))
    entry['header'] = ['geneID',*['D056T'+str(j) for j in reversed(range(10,40))]]
    return rows[10:]+rows[:10]


def test_required_complete_indices_and_full_grid():
    nci = complete.enroll('NCI',fixture('NCI'))
    assert nci['indices']==[2,3,4,5,6]
    assert nci['excluded']==[6,12,18] and nci['missing']==['GSM2480997']
    assert nci['selected']=={'control':{'input':[1,2,3,4,5],'poly':[13,14,15,16,17]},
                             'treated':{'input':[7,8,9,10,11],'poly':[19,20,21,22,23]}}
    assert nci['samples']['GSM2480997']['group'] is None
    ind = complete.enroll('Indiana',fixture('Indiana'))
    assert ind['indices']==[1,2,3] and not ind['missing']
    assert ind['excluded']==[4,5,6,13,14,15]
    assert ind['selected']['treated']['poly']==[16,17,18]


@pytest.mark.parametrize('bad',['replacement','repeat','swap','drop','arm'])
def test_reject_changed_indices(bad):
    site = fixture('NCI')
    row = site['header']
    if bad=='replacement':
        row[1]='GSM2480997'
    elif bad=='repeat':
        row[6]=row[2]
    elif bad=='swap':
        row[2],row[5]=row[5],row[2]
    elif bad=='drop':
        row.pop(18)
    else:
        site['samples'][row[2]]['group'][0]='treated'
    with pytest.raises(ValueError):
        complete.enroll('NCI',site)


def test_curie_requires_file_evidence_even_for_excluded_columns():
    site = fixture('Curie')
    records = aliases(site)
    mapped = complete.enroll('Curie',site,records)
    assert mapped['selected']['control']['input']==[30,29,28]
    assert mapped['selected']['treated']['poly']==[3,2,1]
    assert len(mapped['excluded'])==18
    for key in ('gsm','run','experiment','biosample'):
        changed = [dict(records[0],**{key:'invalid'}),*records[1:]]
        with pytest.raises(ValueError):
            complete.enroll('Curie',site,changed)
    with pytest.raises(ValueError):
        complete.enroll('Curie',site,records[1:])
    with pytest.raises(ValueError):
        complete.enroll('Curie',site,[*records[:-1],records[0]])
    for files in ([],records[1]['files'],['D056T20.R1.fastq.gz','D056T21.R2.fastq.gz'],
                  ['D056T20.R1.fastq.gz','D056T20.R1.fastq.gz'],['sample.D056T20.D056T21.fastq.gz']):
        with pytest.raises(ValueError):
            complete.enroll('Curie',site,[dict(records[0],files=files),*records[1:]])
