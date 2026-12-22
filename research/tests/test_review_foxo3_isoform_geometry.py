import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from foxo3_locus_assignment import lookup_kmers
from review_foxo3_isoform_geometry import resolved_starts


def test_overlapping_isoforms_are_gene_resolvable_without_being_transcript_resolvable():
    sequences={'txA':'ACGAAGGTCGCC','txB':'TTTAAGGTCGCC'}
    owners=lookup_kmers(sequences,sequences.items(),4,fast=False)
    observed=resolved_starts('txA',sequences['txA'],owners,4,5,[7])
    assert 0<observed['single']['resolved']<observed['single']['starts']
    assert observed['paired']['7']['resolved']==3
