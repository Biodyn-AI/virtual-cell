"""Reconcile old protein groups against the full curated human accession history."""
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path
import re
import sys

import numpy as np

from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json, save_npz


def curated_index(lines):
    accession_loci, symbol_loci = defaultdict(set), defaultdict(set)
    primaries, isoforms = {}, set()
    stable_loci=defaultdict(set)
    accessions, gene_lines, stable = [], [], []
    for line in lines:
        if line.startswith('AC   '):
            accessions.extend(part.strip() for part in line[5:].split(';') if part.strip())
        elif line.startswith('GN   '):
            gene_lines.append(line[5:].strip())
        elif line.startswith('CC') and 'IsoId=' in line:
            for value in re.findall(r'IsoId=([^;]+);',line):
                isoforms.update(v.strip() for v in value.split(','))
        elif line.startswith('DR   GeneID;'):
            stable.append('GeneID:'+line.split(';')[1].strip())
        elif line.startswith('DR   HGNC;'):
            stable.append(line.split(';')[1].strip())
        elif line.startswith('DR   Ensembl;'):
            stable.extend(re.findall(r'ENST\d+',line))
        elif line.startswith('//'):
            if not accessions or accessions[0] in primaries:
                raise ValueError('Missing or duplicated primary accession')
            # GN can encode several genes for one identical protein product.
            clean=re.sub(r'\s*\{[^}]*\}','', ' '.join(gene_lines)).upper()
            names=set()
            for block in clean.split(' AND '):
                assignments={key:entry.strip().split(', ') for key,entry in re.findall(
                    r'(NAME|SYNONYMS|ORDEREDLOCUSNAMES|ORFNAMES)=([^;]+)',block)}
                # FASTA GN uses the first locus/ORF name if a named gene is unavailable.
                for key in ('NAME','ORDEREDLOCUSNAMES','ORFNAMES'):
                    if key in assignments:
                        canonical=assignments[key][0];names.add(canonical)
                        for aliases in assignments.values():
                            for alias in aliases:
                                symbol_loci[alias].add(canonical)
                        break
            primaries[accessions[0]]=names
            for acc in accessions:
                accession_loci[acc].update(names)
            for accession in stable:
                stable_loci[accession].update(names)
            accessions, gene_lines, stable = [], [], []
    if accessions or gene_lines:
        raise ValueError('Truncated final protein entry')
    return accession_loci,symbol_loci,primaries,isoforms,stable_loci


def cross_reference(row,reviewed_loci,symbols):
    _,source_gene,hgnc,ncbi,ensembl=row
    keys=set(re.findall(r'HGNC:\d+',hgnc))|{'GeneID:'+n for n in re.findall(r'\d+',ncbi)}|set(re.findall(r'ENST\d+',ensembl))
    if not keys:return set(),'no_stable_id'
    supported=set().union(*(reviewed_loci.get(key,()) for key in keys))
    if len(supported)>1:return supported,'multiple_loci'
    if any(not reviewed_loci.get(key) for key in keys):return set(),'unresolved_stable_id'
    for symbol in source_gene.upper().split():
        if symbols.get(symbol) and not (supported&symbols[symbol]):
            return supported|symbols[symbol],'symbol_conflict'
    return supported,'agreeing_stable_id'


def resolve(accessions,symbols,index,reference_genes):
    accession_loci,symbol_loci,_,isoforms,_=index
    tokens={x.strip().upper() for x in str(accessions).split(';') if x.strip()}
    parents={re.sub(r'-\d+$','',x) for x in tokens}
    loci=set().union(*(accession_loci.get(t,()) for t in parents))
    if len(loci)!=1:
        return None,False,False,'multiple_curated_loci' if loci else 'no_curated_accession'
    gene=loci.pop()
    if gene not in reference_genes:
        return None,False,False,'outside_reference_gene_set'
    # A few spreadsheet symbol cells hold numbers. Use only recognized identifiers.
    for word in str(symbols).upper().split(';'):
        symbol=word.strip()
        possible={symbol} if symbol in reference_genes else symbol_loci.get(symbol)
        if possible and gene not in possible:
            return None,False,False,'conflicting_source_symbol'
    complete=all(accession_loci.get(t)=={gene} for t in parents)
    isoform_support=all(t in isoforms for t in tokens if re.search(r'-\d+$',t))
    return gene,complete,isoform_support,'supported'


def audit(analyses,include_unreviewed=False):
    post=analyses/'2026-12-07-repeat-tabdpt-gpu/post_reboot'
    stage=post/'protein_accession_audit'; earlier=post/'protein_arrested_rate_development'
    native=analyses/'2026-12-07-repeat-turnover-prospects/historic_source_qualification'
    fasta=analyses/'2026-12-07-repeat-turnover-babraham/source/UP000005640_reviewed.fasta'
    archive=stage/'human_reviewed.dat.gz'; prior=json.loads((earlier/'human_rates.json').read_text())
    header=(stage/'headers.txt').read_text().lower()
    if 'x-uniprot-release: '+prior['release'] not in header or digest(fasta)!=prior['fasta']:
        raise ValueError('Historical reference release or sequence file differs')
    expected={}
    with fasta.open() as stream:
        for line in stream:
            if line.startswith('>'):
                sym=re.search(r'\bGN=(\S+)',line)
                expected[line.split('|')[1]]=sym.group(1).upper() if sym else None
    with gzip.open(archive,'rt') as stream:
        index=curated_index(stream)
    unmatched=[acc for acc,symbol in expected.items() if acc not in index[2] or (symbol and symbol not in index[2][acc])]
    if unmatched:
        raise ValueError('Current curated primary differs from the frozen FASTA: '+str(unmatched[:8]))
    source=native/'german_hela_1_pr101183k_si_002.xls'
    if digest(source)!=prior['source'] or digest(earlier/'mapped_rows.json')!=prior['assignments']:
        raise ValueError('Frozen publisher annotations or earlier gene assignments differ')
    sys.path.insert(0,str(next((native/'runtime').glob('xlrd-*.whl'))))
    import xlrd
    sheet=xlrd.open_workbook(str(source),on_demand=True).sheet_by_name('HeLa')
    cols={name:j for j,name in enumerate(sheet.row_values(0))}
    old_rows=json.loads((earlier/'mapped_rows.json').read_text())['rows']
    if len(old_rows)!=sheet.nrows-1:
        raise ValueError('Different source worksheet row count')
    additional={}
    if include_unreviewed:
        native_file=stage/'human_unreviewed_loci.tsv.gz'
        if 'x-uniprot-release: '+prior['release'] not in (stage/'unreviewed_headers.txt').read_text().lower():
            raise ValueError('Different release for the unreviewed entries')
        relevant={re.sub(r'-\d+$','',word.strip()) for record in old_rows for word in str(record[1]).split(';')}
        details={};number=0
        with gzip.open(native_file,'rt') as stream:
            reader=csv.reader(stream,delimiter='\t')
            if next(reader)!=['Entry','Gene Names (primary)','HGNC','GeneID','Ensembl']:
                raise ValueError('Different stable identifier schema')
            for row in reader:
                number+=1
                if row[0] not in relevant:continue
                loci,reason=cross_reference(row,index[4],index[1])
                if loci:index[0][row[0]].update(loci)
                details[row[0]]=dict(raw=row[1:],mapped=sorted(loci),reason=reason)
        stage=stage/'stable_identifier_extension';stage.mkdir(exist_ok=True)
        save_json(stage/'linked_unreviewed.json',details)
        additional=dict(unreviewed_rows=number,source_rows_with_current_unreviewed_accession=len(details),
                        reviewed_links=dict(Counter(v['reason'] for v in details.values())),
                        unreviewed_archive_sha256=digest(native_file),linked_accessions_sha256=digest(stage/'linked_unreviewed.json'))
    counts=Counter(); transitions=Counter();assigned=defaultdict(list);rows=[]
    reference_genes=set(expected.values())-{None}
    for position,acc,symbol,original,old_complete,status in old_rows:
        raw=sheet.row_values(position-1)
        if [raw[cols['Uniprot']],raw[cols['Gene Names']]]!=[acc,symbol]:
            raise ValueError('Workbook accession or physical row changed')
        gene,complete,isoform,reason=resolve(acc,symbol,index,reference_genes)
        if status=='fewer_than_two_unique_peptides':
            gene,complete,isoform,reason=None,False,False,status
        if gene:
            rate,life=raw[cols['kdeg']],raw[cols['half-life t1/2 in h']]
            if not (rate>0 and life>0 and np.isclose(rate*life,np.log(2),rtol=5e-5,atol=1e-8)):
                raise ValueError('Physical rate or time unit differs')
            assigned[gene].append((rate,complete,isoform))
        counts[reason]+=1
        if status=='retained' and gene==original:
            progress='same_locus'
        elif status=='retained':
            progress='withdrawn' if not gene else 'changed_locus'
        else:
            progress='newly_resolved' if gene else 'still_excluded'
        transitions[progress]+=1
        rows.append([position,acc,symbol,original if status=='retained' else None,gene,old_complete,complete,isoform,reason,progress])
    keys=sorted(assigned)
    rates=np.array([np.exp(np.median(np.log([r[0] for r in assigned[g]]))) for g in keys])
    strict=np.array([all(r[1] for r in assigned[g]) for g in keys])
    annotated=np.array([all(r[1] and r[2] for r in assigned[g]) for g in keys])
    table=stage/'human_rates_curated.npz'
    save_npz(table,dict(ids=np.array(keys),rate=rates,all_accessions_resolved=strict,all_suffixes_curated=annotated))
    mapping=stage/'annotated_rows.json'
    save_json(mapping,dict(fields=['row','source_accessions','source_symbols','old_gene','curated_gene','old_complete',
              'curated_accessions_complete','named_isoforms_annotated','reason','transition'],rows=rows))
    with np.load(earlier/'human_rates.npz') as old:
        old_ids=set(old['ids']);old_strict=set(old['ids'][old['all_accessions_resolved']])
    new=set(keys);subset=set(np.array(keys)[strict]);named=set(np.array(keys)[annotated])
    cohorts={}
    for folder,sites in [(earlier,['colorado','padova','colorado_diff']),
                         (analyses/'2026-12-08-repeat-arrested-rate-turnover/extended',['cambridge','nagoya'])]:
        for site in sites:
            with np.load(folder/(site+'_packet.npz')) as b:
                cohorts[site]={}
                for role in ('train_ids','ids'):
                    ids=set(b[role])
                    cohorts[site][role]=dict(total=len(ids),old_supported=len(ids&old_ids),curated_supported=len(ids&new),
                        old_complete=len(ids&old_strict),curated_complete=len(ids&subset),all_named_isoforms_curated=len(ids&named),
                        gained=len(ids&(new-old_ids)),withdrawn=len(ids&(old_ids-new)))
    save_json(stage/'report.json',dict(release=prior['release'],url='https://rest.uniprot.org/uniprotkb/stream?compressed=true&format=txt&query=%28organism_id%3A9606%29%20AND%20%28reviewed%3Atrue%29',
        full_reviewed_human_entries=len(index[2]),frozen_fasta_entries_verified=len(expected),source_sha256=digest(source),
        archive_sha256=digest(archive),previous_mapping_sha256=prior['assignments'],mapping_sha256=digest(mapping),rate_sha256=digest(table),
        counts=dict(counts),transitions=dict(transitions),unique_genes=len(keys),old_genes=len(old_ids),
        old_fully_resolved=len(old_strict),all_curated_accessions=int(strict.sum()),all_named_isoforms_annotated=int(annotated.sum()),
        per_cohort=cohorts,held_measurements_read=0,**additional))


if __name__=='__main__':
    audit(Path(sys.argv[1]).resolve(),len(sys.argv)>2 and sys.argv[2]=='stable')
