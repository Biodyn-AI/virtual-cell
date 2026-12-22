"""Check transcript-level ambiguity of the secondary Carrera FOXO3 isoform estimates."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from foxo3_locus_assignment import FASTA_SHA,RESULTS,document,fasta_records,lookup_kmers,transcript_windows


def resolved_starts(transcript,sequence,owners,k,read_length,fragments):
    # Give every transcript a distinct identity in the established compatibility
    # calculation. This counts starts that uniquely support the source transcript.
    transcript_identity={t:t for members in owners.values() for t in members}
    inventory=transcript_windows(transcript,sequence,owners,transcript_identity,None,k,read_length,fragments)
    def summary(values):
        return dict(starts=values['starts'],resolved=values['single_locus_compatible'])
    return dict(single=summary(inventory['single_end']),paired={k:summary(v) for k,v in inventory['paired_end'].items()})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work',type=Path)
    args=parser.parse_args()
    fasta=args.work/'canonical-transcripts.fa.gz'
    if sha256(fasta.read_bytes()).hexdigest()!=FASTA_SHA:
        raise ValueError('Expected the registered complete transcript reference')
    geometry=RESULTS/'foxo3_locus_geometry.json'
    original=document(geometry,'ceaa41cd06deba5f08b63d47585061e49372fbf6c20487d4cd80e9aa4215c732')
    tx=original['transcripts']['FOXO3']
    selected={t:s for t,s in fasta_records(fasta) if t in tx}
    owners=lookup_kmers(selected,fasta_records(fasta),31)
    payload=dict(reference_sha256=FASTA_SHA,geometry_sha256=sha256(geometry.read_bytes()).hexdigest(),
        reference_read_bp=101,library_mean_fragment_bp=original['fragment_length_scenarios'],
        transcripts={t:resolved_starts(t,s,owners,31,101,original['fragment_length_scenarios']) for t,s in selected.items()})
    target=RESULTS/'foxo3_isoform_geometry.json'
    body=json.dumps(payload,indent=2,sort_keys=True,allow_nan=False)+'\n'
    if target.exists() and target.read_text()!=body:
        raise ValueError('Different FOXO3 isoform geometry already saved')
    target.write_text(body)
