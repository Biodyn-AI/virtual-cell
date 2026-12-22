from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from foxo3_zeisel_probes import component_specificity, probe_design


def test_parse_only_probes_belonging_to_requested_sets():
    lines=['123\tmain\n','\t1\n','\t\t55\tpm:st\t1\t3\t2\tAAC\n',
           '999\tmain\n','\t7\n','\t\t66\tpm:st\t2\t3\t2\tCCC\n']
    assert probe_design(lines,['123'],3)=={'123':{'55':'TTG'}}


def test_vendor_sense_probe_matches_registered_transcript_orientation():
    lines=['2920476\tmain\n','\t1\n','\t\t589237\tpm:st\t18\t25\t13\tGCGCGCTCGACTGTCCGCCAAGGAG\n']
    focal_prefix='GGGAGGAGGAGGAATGTGGAAGGTGGCGGCGCGCGAGCTGACAGGCGGTTCCTC'
    oligo=probe_design(lines,['2920476'])['2920476']['589237']
    assert focal_prefix.index(oligo)==29


def test_near_match_can_disqualify_an_exactly_specific_probe_and_accepts_reverse():
    sets={'1':{'x':'AAC'},'2':{'y':'ATA'}}
    transcripts={'a':'GTTATA','b':'GAAC','c':'AAG'}
    mapping={'a':'FOXO3','b':'FOXO3','c':'FOXO3B'}
    records=component_specificity(sets,transcripts.items(),mapping,'FOXO3',3)
    assert records['1']['exact_specific'] and not records['1']['one_substitution_specific']
    assert records['1']['components']['x']['exact_loci']==['FOXO3']
    assert 'FOXO3B' in records['1']['components']['x']['one_substitution_loci']


def test_batch_mapping_separates_specific_probes_for_different_genes():
    sets={'1':{'x':'AAC'},'2':{'y':'CCC'}}
    tx={'a':'AACTTT','b':'CCCATG'}
    records=component_specificity(sets,tx.items(),{'a':'A','b':'B'},{'1':'A','2':'B'},3)
    assert records['1']['exact_specific'] and records['2']['exact_specific']


def test_isoform_sets_require_every_component_in_the_same_target_transcript():
    from foxo3_zeisel_probes import isoform_projection
    probes={'1':{'x':'AAC','y':'GTA'},'2':{'z':'CAG'}}
    transcripts={'first':'AAACGTA','second':'AAACAG'}
    findings={'1':{'exact_specific':True},'2':{'exact_specific':False}}
    rows=isoform_projection(probes,transcripts,findings)
    assert rows['1']['fully_covered']==['first']
    assert rows['1']['positions']['x']=={'first':[2],'second':[2]}
    assert rows['2']['fully_covered']==['second'] and not rows['2']['locus_specific']


def test_sense_target_competition_excludes_reverse_only_transcripts():
    sets={'p':{'oligo':'AAC'}}
    transcripts={'a':'AACTTT','b':'AGTTAG'}
    mapping={'a':'A','b':'B'}
    conservative=component_specificity(sets,transcripts.items(),mapping,'A',3)
    sense=component_specificity(sets,transcripts.items(),mapping,'A',3,both_strands=False)
    assert conservative['p']['components']['oligo']['exact_loci']==['A','B']
    assert sense['p']['components']['oligo']['exact_loci']==['A']
