"""Audit exact FOXO3/FOXO3B reference discrimination and the registered pooling sensitivity."""
import argparse
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

from review_carrera_rna import RESULTS, RUNS, SIGN_EPSILON, design_contrasts, document, load_matrix, median_log_scales


GENES = {'FOXO3':'ENSG00000118689','FOXO3B':'ENSG00000240445'}
FASTA_SHA = 'b47b5b630e039e52c624a966f2e696444250d6932e7a0c87b7d5008452227cb0'
ENA_SHA = '8fb239d7c2550954b734a7b2f1d45febb7a7e62eeeefda262c4f11479119343c'
COMPLEMENT = str.maketrans('ACGT','TGCA')


def indexed_sequence(sequence):
    bases = sequence.upper().replace('U','T')
    return bases.rstrip('A') if bases.endswith('A'*10) else bases


def canonical(word):
    return min(word,word.translate(COMPLEMENT)[::-1])


def fasta_records(path):
    # The signed input file has exactly one sequence line per transcript.
    with gzip.open(path,'rt') as stream:
        for line in stream:
            if not line.startswith('>'):
                raise ValueError('Expected transcript identifier in the frozen FASTA')
            yield line[1:].strip(),indexed_sequence(next(stream).strip())


def lookup_kmers(selected,reference,k,fast=True,both_strands=True):
    owners,patterns = {},{}
    for sequence in selected.values():
        for i in range(len(sequence)-k+1):
            word = sequence[i:i+k]
            if not set(word)<=set('ACGT'):
                raise ValueError('An ambiguous base intersects a target k-mer')
            key = canonical(word) if both_strands else word
            owners.setdefault(key,set())
            patterns[word] = key
            if both_strands:
                patterns[word.translate(COMPLEMENT)[::-1]] = key
    # An optional Aho–Corasick search scans the 251,645 transcripts once. The
    # direct sliding-window scanner is the independent reference implementation.
    automaton = None
    if fast:
        try:
            import ahocorasick
        except ImportError:
            pass
        else:
            automaton = ahocorasick.Automaton()
            for word,key in patterns.items():
                automaton.add_word(word,key)
            automaton.make_automaton()
    for transcript,sequence in reference:
        hits = ((value for _,value in automaton.iter(sequence)) if automaton is not None else
                (patterns[w] for i in range(len(sequence)-k+1) if (w:=sequence[i:i+k]) in patterns))
        for key in hits:
            owners[key].add(transcript)
    return owners


def transcript_windows(transcript,sequence,owners,mapping,paralogue,k,read_length,fragments):
    if read_length<k or any(length<read_length for length in fragments):
        raise ValueError('Read and fragment geometry is incompatible with seed length')
    gene = mapping[transcript]
    words = [canonical(sequence[i:i+k]) for i in range(len(sequence)-k+1)]
    loci = {word:{mapping[tx] for tx in owners[word]} for word in set(words)}
    def inventory(keys):
        return dict(total=len(keys),locus_specific=sum(loci[w]=={gene} for w in keys),
                    shared_with_paralogue=sum(paralogue in loci[w] for w in keys),
                    shared_with_other_loci=sum(bool(loci[w]-{gene,paralogue}) for w in keys))
    mates = []
    for start in range(len(sequence)-read_length+1):
        seeds = words[start:start+read_length-k+1]
        compatible = set.intersection(*(owners[w] for w in seeds))
        mates.append((any(loci[w]=={gene} for w in seeds),compatible))
    def assess(geometries):
        counts = dict(starts=0,unique_marker=0,single_locus_compatible=0,paralogue_compatible=0)
        for marker,compatible in geometries:
            possible = {mapping[t] for t in compatible}
            if gene not in possible:
                raise ValueError('Reference sequence excluded its own source locus')
            counts['starts']+=1
            counts['unique_marker']+=marker
            counts['single_locus_compatible']+=possible=={gene}
            counts['paralogue_compatible']+=paralogue in possible
        return counts
    paired = {}
    for length in fragments:
        pairs = ((mates[i],mates[i+length-read_length]) for i in range(len(sequence)-length+1))
        paired[str(length)] = assess((a[0] or b[0],a[1]&b[1]) for a,b in pairs)
    return dict(clipped_length=len(sequence),distinct_kmers=inventory(set(words)),kmer_positions=inventory(words),
                single_end=assess(mates),paired_end=paired)


def reference_audit(work,ena,fragments=(202,300,400)):
    fasta,map_path = work/'canonical-transcripts.fa.gz',work/'transcript-genes.tsv'
    seal = document(RESULTS/'flat90_gupta_stock_freeze.json')
    index = document(work/'index.json',seal['sha256_index_metadata'])
    if sha256(fasta.read_bytes()).hexdigest()!=FASTA_SHA or sha256(map_path.read_bytes()).hexdigest()!=index['mapping_sha256']:
        raise ValueError('Transcript reference differs')
    if sha256(ena.read_bytes()).hexdigest()!=ENA_SHA:
        raise ValueError('Read-length registration differs')
    with ena.open() as f:
        runs = list(csv.DictReader(f,delimiter='\t'))
    if sorted(row['run_accession'] for row in runs)!=RUNS or any(row['library_layout']!='PAIRED' or
            int(row['base_count'])!=101*int(row['read_count']) or row['nominal_length'] for row in runs):
        raise ValueError('Unexpected mate or nominal fragment length')
    with map_path.open() as f:
        mapping = dict(csv.reader(f,delimiter='\t'))
    selected = {tx:s for tx,s in fasta_records(fasta) if mapping[tx] in GENES.values()}
    owners = lookup_kmers(selected,fasta_records(fasta),31)
    if len(mapping)!=index['transcript_count'] or set(selected)!={tx for tx,id_ in mapping.items() if id_ in GENES.values()}:
        raise ValueError('Missing frozen reference transcripts')
    output = {}
    for name,gene in GENES.items():
        other, = set(GENES.values())-{gene}
        output[name] = {tx:transcript_windows(tx,seq,owners,mapping,other,31,101,fragments)
                        for tx,seq in selected.items() if mapping[tx]==gene}
    return dict(fasta_sha256=FASTA_SHA,gene_mapping_sha256=index['mapping_sha256'],ena_sha256=ENA_SHA,
                reference_transcripts=len(mapping),reference_genes=len(set(mapping.values())),k=31,observed_mean_read_length=101,
                fragment_length_scenarios=list(fragments),gene_ids=GENES,transcripts=output)


def library_geometry(lines):
    """Join kallisto's inferred fragment mean to the validated worker completion."""
    summaries,run,estimate = {},None,None
    for line in lines:
        if line.startswith('[quant] will process pair 1:'):
            match = re.search(r'/((?:ERR)\d+)[-_]',line)
            if run is not None or match is None:
                raise ValueError('Unexpected quantifier invocation or unfinished pair')
            run = match.group(1)
        elif line.startswith('[quant] estimated average fragment length:'):
            if run is None or estimate is not None:
                raise ValueError('Unmatched average fragment length')
            estimate = float(line.split()[-1])
        elif line.startswith('ERR') and re.fullmatch(r'ERR\d+ \d+ [\d.]+',line):
            label,pairs,_ = line.split()
            if run!=label or estimate is None or not np.isfinite(estimate) or estimate<101 or int(pairs)<=0 or run in summaries:
                raise ValueError('Run completion and estimated fragment length disagree')
            summaries[run] = dict(mean_fragment_bp=estimate,completed_pairs=int(pairs))
            run,estimate = None,None
    if run is not None:
        raise ValueError('Incomplete quantifier invocation')
    return summaries


def full_library_geometry(work,ena):
    inventory,logs = {},{}
    for filename in ['batch.log','lane-A.log','lane-B.log']:
        body = (work/filename).read_bytes()
        parsed = library_geometry(body.decode().splitlines())
        if set(parsed)&set(inventory):
            raise ValueError('A production log repeated another run')
        inventory.update(parsed)
        logs[filename] = sha256(body).hexdigest()
    if set(inventory)!=set(RUNS):
        raise ValueError('Missing production libraries')
    for run,rec in inventory.items():
        identity = document(work/'quant'/run/'identity.json')
        if rec['completed_pairs']!=identity['run_info']['n_processed'] or identity['sample']['run_accession']!=run:
            raise ValueError('Fragment metadata and validated quantification disagree')
        rec['reference_fragment_bp'] = int(rec['mean_fragment_bp']+.5)
    lengths = sorted({r['reference_fragment_bp'] for r in inventory.values()})
    review = reference_audit(work,ena,lengths)
    review.update(kallisto_fragment_estimates=inventory,log_sha256=logs)
    return review


def stock_sensitivity(work,gene_ids=GENES):
    prior = document(RESULTS/'carrera_independent_score_review.json.gz')
    manifest = work/'gene-matrix-manifest.json'
    if sha256(manifest.read_bytes()).hexdigest()!=prior['manifest_sha256']:
        raise ValueError('Different complete matrix release')
    output = dict(manifest_sha256=prior['manifest_sha256'],sample_order=RUNS,normalizations={})
    focal_name,other_name=gene_ids
    for method,filename in [('primary','transcript_summed_TPM.tsv.gz'),('estimated_counts','estimated_fragment_counts.tsv.gz'),
                            ('unscaled_TPM','transcript_summed_TPM.tsv.gz')]:
        path = work/filename
        if sha256(path.read_bytes()).hexdigest()!=prior['table_sha256'][filename]:
            raise ValueError('Complete matrix differs')
        ids,values = load_matrix(path)
        focal,other = [values[ids.index(g)] for g in gene_ids.values()]
        combined = focal+other
        scales = np.ones(12) if method=='unscaled_TPM' else median_log_scales(values)
        fraction = np.divide(other,combined,out=np.full(12,np.nan),where=combined>0)
        views = design_contrasts(np.stack([focal,other,combined]),scales)
        def finite(row):
            return [float(v) if np.isfinite(v) else None for v in row]
        result = {other_name+'_share':finite(fraction),'guides':{},'native_abundance':{focal_name:focal.tolist(),other_name:other.tolist()}}
        for guide,(a,b,pool) in views.items():
            direction = lambda x:np.where(abs(x)<=SIGN_EPSILON,0,np.sign(x))
            result['guides'][guide] = {focal_name:finite(a),other_name:finite(b),'pooled':finite(pool),
                  'pool_minus_'+focal_name:finite(pool-a),'reversed_post_EGF_directions':int((direction(pool[1:])*direction(a[1:])<0).sum())}
        if method=='primary':
            np.testing.assert_allclose(views['guide_balanced'][0],np.asarray(prior['genes'][focal_name]['observed_log2'],dtype=float),
                                       rtol=1e-10,atol=2e-12,equal_nan=True)
        output['normalizations'][method]=result
    return output


def historical_overlap_pairs(work):
    pair_ids={'BRAF':{'BRAF':'ENSG00000157764','BRAFP1':'ENSG00000224775'},
              'PLCG2':{'PLCG2':'ENSG00000197943','ENSG00000289733':'ENSG00000289733'}}
    path=RESULTS/'zeisel_sixteen_sense_target_score.json.gz'
    source=document(path)
    output=dict(historical_probe_source_sha256=sha256(path.read_bytes()).hexdigest(),gene_ids=pair_ids,pairs={})
    for name,ids in pair_ids.items():
        registered=source['genes'][name]['profiles']['registered']['available_sets']
        hits=sum(set(ids.values())<=set(row['exact_loci']) for p in registered for row in source['probe_sets'][p]['components'].values())
        if hits!=({'BRAF':18,'PLCG2':141}[name]):
            raise ValueError('Different same-strand probe overlap for '+name)
        output['pairs'][name]=dict(exact_shared_components=hits,abundance=stock_sensitivity(work,ids))
    return output


def check_isoform_totals(assignment,samples,expected):
    largest = 0.
    for gene,source in expected.items():
        total = np.sum([samples[tx] for tx,target in assignment.items() if target==gene],axis=0)
        if not np.allclose(total,source,rtol=2e-12,atol=1e-12):
            raise ValueError('RNA transcript values disagree with the gene aggregate for '+gene)
        largest = max(largest,float(np.max(abs(total-source))))
    return largest


def transcript_sensitivity(work):
    checked = document(RESULTS/'carrera_independent_score_review.json.gz')
    release = document(work/'gene-matrix-manifest.json',checked['manifest_sha256'])
    primary = document(RESULTS/'flat90_gupta_stock_score.json.gz',checked['official_sha256']['stock'])
    pools = document(RESULTS/'foxo3_locus_stock.json')
    if pools['manifest_sha256']!=checked['manifest_sha256']:
        raise ValueError('Locus totals came from different matrices')
    registered = document(RESULTS/'foxo3_locus_reference.json')['transcripts']
    assignment = {tx:gene for gene,transcripts in registered.items() for tx in transcripts}
    values = {key:{tx:[] for tx in assignment} for key in ('est_counts','tpm')}
    for run in RUNS:
        path=work/'quant'/run/'abundance.tsv'
        if sha256(path.read_bytes()).hexdigest()!=release['library_abundance_sha256'][run]:
            raise ValueError('Changed complete quantification for '+run)
        found=set()
        with path.open() as f:
            for row in csv.DictReader(f,delimiter='\t'):
                tx=row['target_id']
                if tx not in assignment:
                    continue
                if tx in found:
                    raise ValueError('Repeated transcript '+tx)
                found.add(tx)
                for field in values:
                    number=float(row[field])
                    if not np.isfinite(number) or number<0:
                        raise ValueError('Invalid transcript estimate '+tx)
                    values[field][tx].append(number)
        if found!=set(assignment):
            raise ValueError('Missing registered transcripts in '+run)
    output=dict(manifest_sha256=checked['manifest_sha256'],sample_order=RUNS,transcript_to_gene=assignment,methods={})
    for method,field in [('primary','tpm'),('estimated_counts','est_counts'),('unscaled_TPM','tpm')]:
        totals=pools['normalizations'][method]['native_abundance']
        error=check_isoform_totals(assignment,values[field],totals)
        scales=np.array(primary['summary'][method]['size_factors'])
        measurements=np.array([values[field][tx] for tx in assignment])
        contrasts=design_contrasts(measurements,scales)
        rows={}
        for i,(tx,gene) in enumerate(assignment.items()):
            total=np.array(totals[gene])
            fraction=np.divide(measurements[i],total,out=np.full(len(total),np.nan),where=total>0)
            def finite(row):
                return [float(x) if np.isfinite(x) else None for x in row]
            rows[tx]=dict(gene=gene,eligible=min(values['est_counts'][tx])>=10,abundance=measurements[i].tolist(),
                          fraction_of_gene=finite(fraction),log2_by_guide={g:finite(v[i]) for g,v in contrasts.items()})
        output['methods'][method]=dict(max_abs_source_sum_error=error,transcripts=rows)
    return output


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=['reference','geometry','stock','transcripts','related'])
    cli.add_argument('work',type=Path)
    cli.add_argument('--ena',type=Path)
    args=cli.parse_args()
    if args.action in ('reference','geometry') and args.ena is None:
        cli.error('The reference audit needs the registered ENA report.')
    if args.action=='geometry':
        report=full_library_geometry(args.work,args.ena)
    elif args.action=='reference':
        report=reference_audit(args.work,args.ena)
    elif args.action=='transcripts':
        report=transcript_sensitivity(args.work)
    elif args.action=='related':
        report=historical_overlap_pairs(args.work)
    else:
        report=stock_sensitivity(args.work)
    path=RESULTS/('foxo3_locus_'+args.action+'.json')
    serialized=(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+'\n').encode()
    if path.exists() and path.read_bytes()!=serialized:
        raise ValueError('A different record already exists')
    path.write_bytes(serialized)
