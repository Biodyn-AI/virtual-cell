"""Quantify native MCF10A transcript structures and conditional protein-chain costs."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
from hashlib import sha256
from pathlib import Path
import re

from score_flat90_transfer import RESULTS, read_json, require, save, sha
import simulate_ieg_translation_metabolism as finite
from vhcell.ieg_translation_demand import chain_cost

FILES = {
    'ENCFF015UVG.tsv':'3fbeb5ad99b35c4433a97e9432e9a5c139a0199563d65ed2877d7bb4417ba919',
    'ENCFF318XTL.tsv':'53c466396e69bfbaa55dfdc5f5b118442e6bdb3426b59420b605ba9f1bc1703e',
    'gencode.v29.annotation.gtf.gz':'e77a9568d8783f432a03f5e49d8f52d89e8b0e795382cfcb1d93bbd279b0c2b9',
    'gencode.v29.pc_translations.fa.gz':'25583a60a6a37df39f0865cbee6a3f0b82f45778bea3b54eb4049747fc4262b2',
}


def stable(identifier):
    return identifier.split('.')[0]


def annotation(source, target_ids, extra_symbols):
    names = {}
    assignments = {}
    extras = {}
    for line in source:
        if line.startswith('#'):
            continue
        fields = line.rstrip().split('\t')
        if fields[2] not in ('transcript','gene'):
            continue
        attributes = dict(re.findall(r'(\w+) "([^"]+)";', fields[8]))
        gene, name = stable(attributes['gene_id']), attributes['gene_name']
        if gene not in target_ids and name not in extra_symbols:
            continue
        if name in extra_symbols:
            require(extras.setdefault(name,gene)==gene, 'Reference gene name is ambiguous')
        require(names.setdefault(gene,name)==name, 'Conflicting reference names')
        if fields[2]=='transcript':
            assignment = (gene, attributes['transcript_type'])
            transcript = attributes['transcript_id']
            require(assignments.setdefault(transcript,assignment)==assignment, 'Conflicting reference transcript')
    require(set(extras)==extra_symbols and target_ids<=names.keys(), 'Incomplete reference identities')
    return names, extras, assignments


def peptide_index(source, target_ids):
    products = defaultdict(dict)
    header = None
    pieces = []
    # Commit the previous record at each header, including the final one at EOF.
    from itertools import chain
    for line in chain(source, ['>']):
        if line.startswith('>'):
            if header is not None:
                sequence = ''.join(pieces)
                require(len(sequence)==int(header[7]) and len(sequence)>0, 'Protein length mismatch')
                digest = sha256(sequence.encode('ascii')).hexdigest()
                products[header[1]][digest] = stable(header[2]),len(sequence)
            fields = line[1:].strip().split('|')
            header = fields if len(fields)>7 and stable(fields[2]) in target_ids else None
            pieces = []
        elif header is not None:
            pieces.append(line.strip())
    return products


def summarize_library(gene, rows, assignments, products, reference):
    unresolved, peptides = Counter(), Counter()
    lengths = {}
    evidence = []
    total = known = resolved_transcripts = 0
    for transcript, novelty, reads in rows:
        total += reads
        if novelty=='Known':
            known += reads
        assigned_gene, biotype = assignments.get(transcript,(None,None))
        options = products.get(transcript,{})
        reason = None
        if novelty!='Known':
            reason = novelty
        elif assigned_gene is None:
            reason = 'no_exact_version'
        elif assigned_gene!=gene or any(g!=gene for g,_ in options.values()):
            reason = 'translation_gene_mismatch'
        elif len(options)>1:
            reason = 'multiple_sequences'
        elif not options:
            reason = biotype if biotype!='protein_coding' else 'no_reference_translation'
        if reason:
            unresolved[reason] += reads
        else:
            digest, (_,length) = next(iter(options.items()))
            peptides[digest] += reads
            lengths[digest] = length
            resolved_transcripts += 1
        evidence.append(dict(transcript=transcript,novelty=novelty,reads=reads,biotype=biotype,
                             sequence_sha256=None if reason else digest,unresolved_reason=reason))
    resolved = sum(peptides.values())
    require(resolved + sum(unresolved.values())==total, 'Missing library assignments')
    costs = None
    if resolved:
        costs = {currency:sum(chain_cost(lengths[p])[currency]*n for p,n in peptides.items())/resolved
                 for currency in chain_cost(1)}
    return dict(reads=total,known_reads=known,resolved_reads=resolved,resolved_transcripts=resolved_transcripts,
                distinct_sequences=len(peptides),reference_reads=peptides[reference] if reference else None,
                reference_fraction_all=peptides[reference]/total if reference and total else None,
                unresolved=dict(unresolved),sequence_length_range=[min(lengths.values()),max(lengths.values())] if resolved else None,
                conditional_cost=costs,sequence_read_counts=dict(peptides),sequence_lengths=lengths,transcripts=evidence)


def audit(directory):
    receipts = {name:sha(directory/name) for name in FILES}
    require(receipts==FILES,'Input content differs from enrolled source')
    ids = read_json(RESULTS/'flat90_gupta_stock_freeze.json')['target_ids'].copy()
    ledger, ledger_digest = finite.load_reference_ledger()
    refs = {g:ledger['references'][g][finite.REFERENCE_IDS[g][0]] for g in finite.GENES}
    refs.update(finite.extra_chain_references())
    with gzip.open(directory/'gencode.v29.annotation.gtf.gz','rt') as gtf:
        names, extras, assignments = annotation(gtf,set(ids.values()),set(refs)|{'FZR1','CDH1'})
    require(all(g not in ids or ids[g]==i for g,i in extras.items()),'Donor and reference gene disagree')
    ids.update(extras)
    require(len(set(ids.values()))==len(ids),'Two model labels alias one target')
    with gzip.open(directory/'gencode.v29.pc_translations.fa.gz','rt') as fasta:
        products = peptide_index(fasta, set(ids.values()))
    genes = {g:dict(stable_gene_id=i,reference_gene_name=names[i],libraries={},
                    funded_reference=refs.get(g)) for g,i in ids.items()}
    for rep, filename in enumerate(['ENCFF015UVG.tsv','ENCFF318XTL.tsv'],1):
        rows, seen = defaultdict(list), set()
        with (directory/filename).open() as source:
            reader = csv.DictReader(source,delimiter='\t')
            column = f'rep{rep}ENCSR813UIT'
            require(reader.fieldnames[-1]==column,'Library label mismatch')
            for row in reader:
                gene = stable(row['annot_gene_id'])
                if gene not in names:
                    continue
                transcript = row['annot_transcript_id']
                require(row['annot_gene_name']==names[gene] and transcript not in seen,'TALON reference conflict')
                seen.add(transcript)
                count = int(row[column])
                require(count>=0,'Negative read count')
                if count:
                    rows[gene].append((transcript,row['transcript_novelty'],count))
        for g,i in ids.items():
            genes[g]['libraries'][column] = summarize_library(i,rows[i],assignments,products,
                                                              refs[g]['sequence_sha256'] if g in refs else None)
    return dict(experiment='ENCSR813UIT',source_sha256=receipts,reference_ledger_sha256=ledger_digest,
                roster_sha256=sha(RESULTS/'flat90_gupta_stock_freeze.json'),genes=genes,scorer_sha256=sha(Path(__file__)))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    args = parser.parse_args()
    save(RESULTS/'mcf10a_panel_isoforms.json.gz', audit(args.source))
