"""Score frozen whole-protein and phosphoprotein responses in the Feng MCF10A study."""
import argparse
from collections import defaultdict
from hashlib import sha256
from itertools import groupby
import math
from pathlib import Path
import re
from statistics import median,mean

from native_rna_coverage import ROOT,read,write


SOURCE = {'time':'4ac36a771cfd7772e0f453af72751f9be933109f52d63df0f2afe24d92ec1cfc',
          'dose':'6bfda82e39f07e05d65db16f25801243d555305963f40c3da32827488761a73c',
          'fasta':'6227dc7449e3cc56957e6ad69a0c587bf1d38a8ab8ad4da565e27b201fd249e0'}
GENES = {'Q13541':'EIF4EBP1','P01106':'MYC','Q13535':'ATR','P62993':'GRB2','P01100':'FOS'}


def protein_sequences(fasta):
    proteins = {}
    with fasta.open() as stream:
        for header,lines in groupby(stream,key=lambda line:line.startswith('>')):
            if header:
                accession = next(lines).split('|')[1]
            else:
                proteins[accession] = ''.join(line.strip() for line in lines)
    return proteins


def unique_backbone(peptide,accession,proteins):
    # Resolve marked oxidation and phosphorylation on the peptide, preserving its amino acids.
    parts = peptide.split('.')
    if len(parts)!=3 or not re.fullmatch(r'[A-Z*]+',parts[1]):
        raise ValueError('Unrecognized peptide notation')
    seq = parts[1].replace('*','')
    query = seq.replace('I','L')
    hits = [a for a,s in proteins.items() if query in s.replace('I','L')]
    return seq if hits==[accession] else None


def localized_site(residue,quality,threshold):
    match = re.fullmatch(r'([STY])(\d+)([sty])',str(residue))
    if match and match[1].lower()==match[3] and quality is not None and quality>=threshold:
        return match[1]+match[2]
    return None


def channel_map(header,panel):
    # The original workbook includes formatted trailing columns with empty labels.
    header = [name for name in header if isinstance(name,str)]
    if panel=='time':
        condition = r'MCF10A_EGF_(\d+)m_(R\d+)_\d+'
        reference = r'MCF10A_Control_(R\d+)_\d+'
    elif panel=='dose':
        condition = r'EGF_(\d+(?:\.\d+)?)_(R\d+)'
        reference = r'EGF_0\.00_(R\d+)'
    else:
        raise ValueError('Unknown study panel')
    controls = {m[1]:s for s in header if (m:=re.fullmatch(reference,s))}
    pairs = {}
    for name in header:
        match = re.fullmatch(condition,name)
        if match and float(match[1])>0:
            pairs[f'{float(match[1]):g}/{match[2]}'] = (name,controls[match[2]])
    if not pairs:
        raise ValueError('No paired assay channels')
    return pairs


def available(values):
    defined = [v for v in values if v is not None]
    return median(defined) if defined else None


def global_summary(rows,channels):
    variants = defaultdict(list)
    for backbone,contrasts in rows:
        variants[backbone].append(contrasts)
    collapsed = {seq:{c:available(v[c] for v in curves) for c in channels} for seq,curves in variants.items()}

    def aggregate(backbones):
        return {c:available(collapsed[s][c] for s in backbones) for c in channels}

    site_free = [s for s in collapsed if not set(s)&set('STY')]
    return dict(per_backbone=collapsed,site_free_backbones=site_free,site_free=aggregate(site_free),
                all=aggregate(collapsed),omit_backbone={s:aggregate(collapsed.keys()-{s}) for s in collapsed})


def read_panel(workbook,panel,proteins):
    import openpyxl
    book = openpyxl.load_workbook(workbook,read_only=True,data_only=True)
    global_rows = defaultdict(list)
    phospho_rows = {n:defaultdict(list) for n in (60,19)}
    try:
        global_sheet,phospho_sheet = book.worksheets[1:]
        for sheet in (global_sheet,phospho_sheet):
            iterator = sheet.values
            header = next(iterator)
            pairs = channel_map(header,panel)
            indices = {n:i for i,n in enumerate(header)}
            for row in iterator:
                accession = row[indices['UniProt']]
                if accession not in GENES or (sheet==phospho_sheet and accession!='Q13541'):
                    continue
                peptide = row[indices['Peptide']]
                seq = unique_backbone(peptide,accession,proteins)
                if seq is None:
                    continue
                contrasts = {}
                for label,(numerator,denominator) in pairs.items():
                    a,b = row[indices[numerator]],row[indices[denominator]]
                    contrasts[label] = (float(a-b) if all(isinstance(v,(float,int)) and math.isfinite(v) for v in (a,b)) else None)
                if sheet==global_sheet:
                    global_rows[GENES[accession]].append((seq,contrasts))
                    continue
                # Confirm the submitted single marked site maps to the same canonical residue.
                marked = peptide.split('.')[1]
                motif = list(re.finditer(r'[STY]\*',marked))
                if len(motif)!=1 or proteins[accession].count(seq)!=1:
                    continue
                at = proteins[accession].index(seq)+len(marked[:motif[0].start()].replace('*',''))+1
                identity = motif[0].group()[0]+str(at)
                for threshold,rows in phospho_rows.items():
                    if localized_site(row[indices['Residue']],row[indices['AScore']],threshold)==identity:
                        rows[identity].append((seq,contrasts))
    finally:
        book.close()
    return ({gene:global_summary(rows,pairs) for gene,rows in global_rows.items()},
            {n:{site:global_summary(rows,pairs) for site,rows in group.items()} for n,group in phospho_rows.items()})


def comparisons(curve,forecasts,panel,observable):
    grouped = defaultdict(list)
    for label,value in curve.items():
        if value is not None:
            grouped[float(label.split('/')[0])].append(value)
    observed = {condition:mean(reps) for condition,reps in grouped.items()}
    comparison = {}
    for name,archive in forecasts.items():
        predicted = {}
        for condition,obs in observed.items():
            dose,minute,reference = ((1.,condition,'own_T0') if panel=='time' else (condition,4.,'matched_untreated'))
            values = archive['folds'][str(dose)][reference][observable]
            predicted[condition] = math.log2(values[archive['minutes'].index(minute)])
        comparison[name] = predicted
    comparison['constant'] = dict.fromkeys(observed,0.)
    mae = {n:mean(abs(vals[t]-obs) for t,obs in observed.items()) if observed else None for n,vals in comparison.items()}
    replicated = [t for t in observed if len(grouped[t])>=2]
    replicated_mae = {n:mean(abs(vals[t]-observed[t]) for t in replicated) if replicated else None for n,vals in comparison.items()}
    directional = [t for t,v in observed.items() if abs(v)>=.05]
    signed = {n:sum(vals[t]*observed[t]>0 for t in directional) for n,vals in comparison.items()}
    return dict(observed_log2=observed,n_rep={k:len(v) for k,v in grouped.items()},predicted_log2=comparison,
                mae=mae,replicated_mae=replicated_mae,direction_n=len(directional),direction_matches=signed)


def score(directory,seal):
    paths = {'time':directory/'feng-time.xlsx','dose':directory/'feng-dose.xlsx','fasta':directory/'feng-source.fasta'}
    for n,p in paths.items():
        if sha256(p.read_bytes()).hexdigest()!=SOURCE[n]:
            raise ValueError('Source checksum mismatch for '+n)
    freeze = read(seal)
    forecasts = {}
    for name,identity in freeze['forecasts'].items():
        path = ROOT/'results'/('eif4ebp1_feng_'+name+'.json.gz')
        if sha256(path.read_bytes()).hexdigest()!=identity:
            raise ValueError('Forecast differs from its freeze')
        forecasts[name] = read(path)
    proteins = protein_sequences(paths['fasta'])
    panels = {}
    for panel in ('time','dose'):
        total,sites = read_panel(paths[panel],panel,proteins)
        stock = {g:{agg:comparisons(q[agg],forecasts,panel,g) for agg in ('all','site_free')}
                 for g,q in total.items() if g=='EIF4EBP1' or len(q['per_backbone'])>=2}
        phospho = {}
        for threshold,localized in sites.items():
            phospho[threshold] = {}
            for site,q in localized.items():
                treatments = q['all']
                conclusions = {'amount':comparisons(treatments,forecasts,panel,'phosphorylated_amount')}
                for agg in ('all','site_free'):
                    control = total['EIF4EBP1'][agg]
                    fraction = {k:v-control[k] if v is not None and control[k] is not None else None for k,v in treatments.items()}
                    conclusions['fraction_'+agg] = comparisons(fraction,forecasts,panel,'phosphorylated_fraction')
                phospho[threshold][site] = conclusions
        panels[panel] = dict(peptide_contrasts=total,phosphopeptide_contrasts=sites,whole_protein=stock,phosphorylation=phospho)
    return dict(inputs_sha256=SOURCE,freeze_sha256=sha256(seal.read_bytes()).hexdigest(),
                executed_scorer_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),panels=panels)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir',type=Path,required=True)
    parser.add_argument('--freeze',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    opts = parser.parse_args()
    write(opts.output,score(opts.source_dir,opts.freeze))
