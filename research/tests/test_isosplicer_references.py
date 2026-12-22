"""Synthetic coordinate/reference checks; no network or native model calls."""
import pytest
from vhcell.isosplicer_references import splice_genomic, transcript_paths, genbank_records


def test_half_open_plus_strand_exons_are_spliced_without_offset_guess():
    assert splice_genomic('AAACCCGGGTTT',100,[(100,103),(109,112)],'+')=='AAATTT'
    for exons,strand in [([(99,103),(109,112)],'+'),([(100,104),(103,112)],'+'),
                         ([(109,112),(100,103)],'+'),([(100,103)],'-')]:
        with pytest.raises(ValueError):splice_genomic('AAACCCGGGTTT',100,exons,strand)


def test_transcript_path_uses_the_accepted_site_indices_and_intron_boundaries():
    rows=[{'Feature':'gene','Start':100,'End':112,'Strand':'+','Chromosome':'chr'},
          {'Feature':'exon','Start':100,'End':103,'Strand':'+','Chromosome':'chr','transcript_id':'TX.1','exon_number':'1'},
          {'Feature':'exon','Start':109,'End':112,'Strand':'+','Chromosome':'chr','transcript_id':'TX.1','exon_number':'2'}]
    topology={'gene_length_nt':12,'sites_nt':[3,9],'site_labels':['A','a'],
              'site_indices':{'5P':{'3':0},'3P':{'9':1}},'allowed_splice_pairs':[['A','a']],
              'defined_species':['m_gene_Aa']}
    report=transcript_paths(rows,topology,'gene')
    assert report['transcripts']['TX.1']['source_species']=='m_gene_Aa'
    assert report['transcripts']['TX.1']['spliced_length']==6
    changed=[dict(row) for row in rows];changed[2]['Start']=108
    with pytest.raises(ValueError):transcript_paths(changed,topology,'gene')


def test_genbank_origin_and_version_must_be_complete_and_unambiguous():
    source='LOCUS       TEST 6 bp RNA linear\nDEFINITION  synthetic RNA.\nVERSION     NR_123.1\nFEATURES             Location/Qualifiers\nORIGIN\n        1 aaacgt\n//\n'
    record=genbank_records(source)['NR_123.1']
    assert record['sequence']=='AAACGT' and record['CDS_locations']==[]
    for bad in [source.replace('6 bp','7 bp'),source+source,source.replace('aaacgt','aaacgn')]:
        with pytest.raises(ValueError):genbank_records(bad)
