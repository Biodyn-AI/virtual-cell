"""Bound the interpretation of the single-plex MYC ratio using matched core histone peptides."""
import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
from math import isfinite, log2
from pathlib import Path
import re
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
GENE = re.compile(r'(H2A|H2B|H3|H4)C[0-9]+$')


def matching_family(peptide, proteins):
    """An isobaric match outside the reported canonical family disqualifies the peptide."""
    needle = peptide.replace('I','L')
    hits = {family for family, sequence in proteins if needle in sequence.replace('I','L')}
    return next(iter(hits)) if len(hits) == 1 else None


def reference_fold(families, myc):
    by_family = {family:{'distinct_peptides':len(peptides),
                         'fold':2**median(median(values) for values in peptides.values())}
                 for family,peptides in families.items() if peptides}
    folds = [log2(f['fold']) for f in by_family.values()]
    total = 2**median(folds) if len(folds)>=2 else None
    omitted = [myc/2**median(folds[:i]+folds[i+1:]) for i in range(len(folds))] if total else []
    return dict(families=by_family, histone_fold=total, MYC_fold=myc, MYC_over_histone_fold=myc/total if total else None,
                equal_MYC_per_cell_DNA_fold=total/myc if total else None,
                omit_one_family_MYC_over_histone_range=[min(omitted),max(omitted)] if omitted else None)


def search_proteins(path):
    proteins = []
    header, chunks = None, []
    def record():
        match = re.search(r' GN=(\S+)', header)
        family = GENE.fullmatch(match[1]) if match and header.startswith('>sp|') and ' OX=9606 ' in header else None
        proteins.append((family[1] if family else None,''.join(chunks).replace('I','L')))
    with path.open() as stream:
        for line in stream:
            if line.startswith('>'):
                if header is not None:
                    record()
                header, chunks = line.rstrip(), []
            else:
                chunks.append(line.strip())
        if header is not None:
            record()
    return proteins


def analyze(directory):
    prior_body = (ROOT/'results/myc_mclean_tmt_24h.json').read_bytes()
    prior = json.loads(prior_body)
    files = {'database':next(directory.glob('sequence/*.fas')), 'peptides':directory/'search/abundance_peptide_None.tsv',
             'channel':directory/'metadata/experiment_annotation.tsv'}
    digests = {name:sha256(path.read_bytes()).hexdigest() for name,path in files.items()}
    if any(digest != prior['files'][name]['sha256'] for name,digest in digests.items()):
        raise ValueError('Unexpected TMT sequence database, peptide intensities or channel map')
    proteins = search_proteins(files['database'])
    by_sequence = {}
    eligible = []
    with files['peptides'].open() as stream:
        for row in csv.DictReader(stream,delimiter='\t'):
            source = GENE.fullmatch(row['Gene'])
            if not source:
                continue
            sequence = row['Peptide']
            if not re.fullmatch(r'[ACDEFGHIKLMNPQRSTVWY]+',sequence):
                raise ValueError(f'Unexpected peptide format {sequence}')
            key = sequence.replace('I','L')
            if key not in by_sequence:
                by_sequence[key] = matching_family(sequence, proteins)
            if by_sequence[key] == source[1]:
                eligible.append((source[1],key,row))
    output = dict(source_sha256=digests, MYC_receipt_sha256=sha256(prior_body).hexdigest(),
                  FASTA_records=len(proteins), candidate_peptides=len(by_sequence),
                  matched_canonical_peptides=sum(f is not None for f in by_sequence.values()), hours={})
    for hour in (1,24):
        cases = {}
        for label, threshold in [('primary',0.99), ('all_identifications',0.)]:
            families = defaultdict(lambda:defaultdict(list))
            for family,sequence,row in eligible:
                try:
                    e,p = [float(row[f'{arm}_{hour}hr']) for arm in ('egf','pbs')]
                    probability = float(row['MaxPepProb'])
                except ValueError:
                    continue
                if all(isfinite(v) for v in (e,p,probability)) and min(e,p)>0 and probability >= threshold:
                    families[family][sequence].append(log2(e/p))
            cases[label] = reference_fold(families,prior['gene'][f'egf_over_pbs_{hour}hr'])
            cases[label]['peptide_folds'] = {f:{s:2**median(v) for s,v in p.items()} for f,p in families.items()}
        output['hours'][hour] = cases
    return output


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    audit = analyze(args.source)
    with args.output.open('x') as stream:
        json.dump(audit,stream,indent=2,sort_keys=True,allow_nan=False)
        stream.write('\n')
