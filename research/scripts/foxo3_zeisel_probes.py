"""Re-examine the original FOXO3 exon probe sets for exact and one-substitution cross-hybridization."""
import argparse
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re

from foxo3_locus_assignment import COMPLEMENT, FASTA_SHA, GENES, canonical, fasta_records, lookup_kmers
from review_carrera_rna import RESULTS, document
from zeisel_precursor import exon_curve, matrix_signals


PGF_SHA = 'bdb3036cd3051dd2a42116c516b4fe260495432d94ab7404ba6191d3ad460d76'


def probe_design(lines,registered,length=25):
    result = {key:{} for key in registered}
    current = None
    for line in lines:
        if line[:1].isdigit():
            name,kind = line.strip().split('\t')[:2]
            current = name if name in result and kind=='main' else None
        elif current and line.startswith('\t\t'):
            probe,kind,gc,size,_,word = line.strip().split('\t')
            if kind!='pm:st' or len(word)!=length or int(size)!=length or int(gc)!=word.count('G')+word.count('C') or probe in result[current]:
                raise ValueError('Malformed component probe in '+current)
            # Affymetrix writes the on-chip sense-target probe from 3' to 5'.
            # Its complement, in the same displayed order, gives target RNA 5' to 3'.
            result[current][probe]=word.translate(COMPLEMENT)
    if not all(result.values()):
        raise ValueError('A registered FOXO3 probe set is missing')
    return result


def component_specificity(sets,reference,mapping,focal,k,both_strands=True):
    variants = {}
    for components in sets.values():
        for word in components.values():
            variants[word] = {word[:i]+nt+word[i+1:] for i,original in enumerate(word) for nt in 'ACGT' if nt!=original}
    candidates = {word:word for seq,single_changes in variants.items() for word in (seq,*single_changes)}
    owners = lookup_kmers(candidates,reference,k,both_strands=both_strands)
    def memberships(word):
        return owners[canonical(word) if both_strands else word]
    result = {}
    for probe_set,components in sets.items():
        target = focal[probe_set] if isinstance(focal,dict) else focal
        rows = {}
        for probe,word in components.items():
            exact = {mapping[tx] for tx in memberships(word)}
            near = {mapping[tx] for sequence in variants[word] for tx in memberships(sequence)}
            rows[probe] = dict(exact_loci=sorted(exact),one_substitution_loci=sorted(near))
        exact_pass = all(row['exact_loci']==[target] for row in rows.values())
        result[probe_set] = dict(components=rows,exact_specific=exact_pass,
                  one_substitution_specific=exact_pass and all(set(row['one_substitution_loci'])<={target} for row in rows.values()))
    return result


def isoform_projection(sets,transcripts,findings):
    """Locate each sense-target probe on the positive transcript sequence, using one-based starts."""
    rows={}
    for probe_set,components in sets.items():
        positions={}
        for probe,word in components.items():
            starts={tx:[m.start()+1 for m in re.finditer(f'(?={word})',s)] for tx,s in transcripts.items()}
            positions[probe]={tx:v for tx,v in starts.items() if v}
        covered=set.intersection(*(set(v) for v in positions.values()))
        rows[probe_set]=dict(locus_specific=findings[probe_set]['exact_specific'],fully_covered=sorted(covered),positions=positions)
    return rows


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('pgf',type=Path)
    cli.add_argument('reference',type=Path)
    cli.add_argument('matrix',type=Path)
    cli.add_argument('--isoforms',action='store_true',help='Save exact sense-target positions and isoform-restricted curves.')
    args=cli.parse_args()
    seal=document(RESULTS/'flat90_gupta_stock_freeze.json')
    registry=document(RESULTS/'flat90_external_registration.json.gz',seal['sha256_registry'])
    exons=document(RESULTS/'zeisel_exon_replicates.json.gz')
    minutes=exons['minutes']
    sets=registry['genes']['FOXO3']['core_probes']
    fasta=args.reference/'canonical-transcripts.fa.gz'
    map_path=args.reference/'transcript-genes.tsv'
    index=document(args.reference/'index.json',seal['sha256_index_metadata'])
    if sha256(args.pgf.read_bytes()).hexdigest()!=PGF_SHA or sha256(fasta.read_bytes()).hexdigest()!=FASTA_SHA or sha256(map_path.read_bytes()).hexdigest()!=index['mapping_sha256']:
        raise ValueError('Incorrect probe or transcript identity')
    body=args.matrix.read_bytes()
    if sha256(body).hexdigest()!=exons['matrix_sha256']:
        raise ValueError('Different historical array matrix')
    with gzip.open(args.pgf,'rt') as f:
        design=probe_design(f,sets)
    with map_path.open() as f:
        mapping=dict(csv.reader(f,delimiter='\t'))
    findings=component_specificity(design,fasta_records(fasta),mapping,GENES['FOXO3'],25)
    if GENES['FOXO3'] not in findings['2920476']['components']['589237']['exact_loci']:
        raise ValueError('Known FOXO3 sense-target orientation control failed')
    measured=matrix_signals(body,'GSE24391',set(sets))
    reports={}
    for label,group in [('all_registered',sets),('exact_specific',[p for p in sets if findings[p]['exact_specific']]),
                        ('one_substitution_specific',[p for p in sets if findings[p]['one_substitution_specific']])]:
        available={p:measured[p] for p in group if p in measured}
        labels=['ABC','A','B','C','BC','AC','AB']
        reports[label]=dict(probe_sets=group,available=sorted(available),
                            curves={r:exon_curve(available,r,minutes) for r in labels} if available else {})
    historical=exons['genes']['FOXO3']
    old={'ABC':historical['exonic_log2'],**historical['label_log2'],
         **{r:historical['leave_one_label_out'][omitted] for r,omitted in [('BC','A'),('AC','B'),('AB','C')]}}
    if reports['all_registered']['curves']!=old:
        raise ValueError('Historical processed-probe reconstruction differs')
    report=dict(pgf_sha256=PGF_SHA,reference_sha256=FASTA_SHA,gene_map_sha256=index['mapping_sha256'],matrix_sha256=exons['matrix_sha256'],
                minutes=minutes,series='GSE24391',gene_ids=GENES,probe_sets=findings,profiles=reports,
                orientation='complement 3-prime-to-5-prime pm:st probe, then search both transcript orientations')
    path=RESULTS/'foxo3_zeisel_probe_specificity.json.gz'
    serialized=gzip.compress(json.dumps(report,sort_keys=True,allow_nan=False).encode(),mtime=0)
    if path.exists() and path.read_bytes()!=serialized:
        raise ValueError('A different probe audit already exists')
    path.write_bytes(serialized)
    if args.isoforms:
        selected={tx:s for tx,s in fasta_records(fasta) if mapping[tx] in GENES.values()}
        positions=isoform_projection(design,selected,findings)
        groups={}
        # Exact locus specificity was already assessed against every reference
        # transcript. Group sets by the FOXO3 isoforms containing all their PM probes.
        for name,row in positions.items():
            if row['locus_specific'] and name in measured:
                key=','.join(row['fully_covered'])
                if not key:
                    raise ValueError('Locus-specific set has no fully covered isoform')
                groups.setdefault(key,[]).append(name)
        curves={key:{label:exon_curve({p:measured[p] for p in members},label,minutes)
                     for label in ('ABC','A','B','C','AB','AC','BC')} for key,members in groups.items()}
        isoforms=dict(reference_sha256=FASTA_SHA,pgf_sha256=PGF_SHA,probe_audit_sha256=sha256(serialized).hexdigest(),
                     minutes=minutes,transcript_to_gene={t:mapping[t] for t in selected},positions=positions,
                     locus_specific_set_groups=groups,group_curves=curves)
        dest=RESULTS/'foxo3_zeisel_transcript_coverage.json'
        payload=(json.dumps(isoforms,sort_keys=True,indent=2)+'\n').encode()
        if dest.exists() and dest.read_bytes()!=payload:
            raise ValueError('A different isoform analysis already exists')
        dest.write_bytes(payload)


if __name__=='__main__':
    main()
