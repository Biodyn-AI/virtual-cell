"""Evaluate frozen native whole-protein stocks against Boston's matched WCP TMT cultures."""
import argparse
import csv
from hashlib import sha256
from math import log2
from pathlib import Path
from statistics import mean
from xml.etree import ElementTree as ET
import zipfile

import numpy as np
from scipy.optimize import linear_sum_assignment

from score_flat90_transfer import RESULTS, read_json, require, save, sha

NS='{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
RID='{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id'
GENES=('DUSP6','FOS','MYC','ATR','EIF4EBP1','GRB2','MAPK1','RPS6KA4','TNFRSF10A')
TIMES=[0,4,24,48,72,96,120,144,192,288]


def map_channels(raw,author):
    require(raw.shape==author.shape and raw.ndim==3 and raw.shape[1:]==(3,10), 'Incomplete paired TMT alignments')
    raw=raw-raw.mean(axis=2,keepdims=True)
    author=author-author.mean(axis=2,keepdims=True)
    comparisons={}
    for a in range(3):
        for b in range(3):
            cov=np.corrcoef(raw[:,a,:].T,author[:,b,:].T)[:10,10:]
            require(np.isfinite(cov).all(),'Zero variance in channel reference')
            rows,cols=linear_sum_assignment(-cov)
            matches=cov[rows,cols]
            others=cov.copy()
            others[rows,cols]=-np.inf
            comparisons[a,b]=dict(clocks=cols.tolist(),quality=matches.tolist(),next_margin=(matches-others.max(axis=1)).tolist())
    matrix=np.array([[sum(comparisons[a,b]['quality']) for b in range(3)] for a in range(3)])
    rows,cols=linear_sum_assignment(-matrix)
    pairs=[comparisons[a,b] for a,b in zip(rows,cols)]
    return dict(raw_to_author_plex=cols.tolist(),raw_to_author_clock=[p['clocks'] for p in pairs],
                matched_correlations=[p['quality'] for p in pairs],next_clock_margins=[p['next_margin'] for p in pairs])


def paired_stock_score(groups,models):
    require(bool(groups) and all(len(v)==3 and np.isfinite(v).all() for v in groups.values()), 'Three biological ratios required')
    predictions={**models,'constant':{g:0. for g in groups}}
    output={}
    for model,curve in predictions.items():
        require(groups.keys()==curve.keys(), 'Different protein roster')
        error=lambda indices:mean(abs(mean(groups[g][i] for i in indices)-curve[g]) for g in groups)
        output[model]=dict(mae=error(range(3)),per_gene_absolute={g:abs(mean(v)-curve[g]) for g,v in groups.items()},
                           sign_matches=sum(mean(v)*curve[g]>0 for g,v in groups.items()),
                           independent_plex_mae=[error([i]) for i in range(3)],
                           omit_one_plex_mae=[error([j for j in range(3) if j!=i]) for i in range(3)])
    return dict(within_plex_observed=groups,mean_observed={g:mean(v) for g,v in groups.items()},models=output)


def gene_name(name):
    unique={s.strip() for s in name.split(';') if s.strip()}
    return next(iter(unique)) if len(unique)==1 else None


def parsed_wcp(path,closed):
    known={}
    duplicates=set()
    with zipfile.ZipFile(path) as archive:
        doc=ET.fromstring(archive.read('xl/workbook.xml'))
        sheet=next(s for s in doc.iter(NS+'sheet') if s.get('name')=='WCP')
        rel=ET.fromstring(archive.read('xl/_rels/workbook.xml.rels'))
        sheet_path=next(x.get('Target') for x in rel if x.get('Id')==sheet.get(RID))
        strings=[]
        with archive.open('xl/sharedStrings.xml') as source:
            for _,s in ET.iterparse(source,events=['end']):
                if s.tag==NS+'si':
                    strings.append(''.join(t.text or '' for t in s.iter(NS+'t')))
                    s.clear()
        with archive.open('xl/'+sheet_path) as source:
            rows=(x for _,x in ET.iterparse(source,events=['end']) if x.tag==NS+'row')
            headers=next(rows)
            c={x.get('r'):strings[int(x.findtext(NS+'v'))] for x in headers.findall(NS+'c') if x.get('t')=='s'}
            require(c['A1']=='Gene.names' and c['B1']=='Control' and c['E1']=='4 hours' and c['H1']=='Day 1','Changed WCP assay')
            sub=next(rows)
            cols={}
            for x in sub.findall(NS+'c'):
                if x.get('t')=='s':
                    lbl=strings[int(x.findtext(NS+'v'))]
                    a,b=lbl.replace('T','').split('_r')
                    cols[x.get('r')[:-1]]=(int(b)-1,int(a))
            require(set(cols.values())=={(a,b) for a in range(3) for b in range(10)},'Different WCP plex layout')
            for entry in rows:
                cells=entry.findall(NS+'c')
                if not cells or cells[0].get('t')!='s':
                    entry.clear()
                    continue
                name=gene_name(strings[int(cells[0].findtext(NS+'v'))])
                if name and name not in closed:
                    if name in known:
                        duplicates.add(name)
                    else:
                        profile=np.full((3,10),np.nan)
                        for cell in cells[1:]:
                            col=cell.get('r').rstrip('0123456789')
                            if col in cols and cell.findtext(NS+'v') and cell.get('t','n')=='n':
                                profile[cols[col]]=float(cell.findtext(NS+'v'))
                        known[name]=profile
                entry.clear()
    return {g:a for g,a in known.items() if g not in duplicates},sorted(duplicates)


def raw_wcp(path,closed):
    accepted={}
    identities={}
    duplicates=set()
    with path.open() as stream:
        for row in csv.DictReader(stream,delimiter='\t'):
            gene=gene_name(row['Gene names'])
            if not gene or gene in closed:
                continue
            if any(row[name]=='+' for name in ('Reverse','Potential contaminant','Only identified by site')):
                continue
            peptide_count=int(row['Peptides'])
            unique=int(row['Unique peptides'])
            if peptide_count<2 or unique<1:
                continue
            profile=np.array([[float(row[f'Reporter intensity corrected {t} {r}'] or 0.) for t in range(10)] for r in 'ABC'])
            if np.count_nonzero(profile>0)<21:
                continue
            if gene in accepted:
                duplicates.add(gene)
            else:
                accepted[gene]=profile
                if gene in GENES:
                    identities[gene]=dict(proteins=row['Protein IDs'],majority=row['Majority protein IDs'],
                                         peptides=peptide_count,unique_peptides=unique,positive_reporters=int(np.count_nonzero(profile>0)))
    return {g:a for g,a in accepted.items() if g not in duplicates},identities,sorted(duplicates)


def channel_identity(author,raw):
    genes=sorted(g for g in author.keys()&raw.keys() if g not in GENES and np.isfinite(author[g]).all() and np.min(raw[g])>0)
    groups={}
    for parity,label in [(0,'train'),(1,'validate')]:
        used=[g for g in genes if sha256(g.encode()).digest()[0]%2==parity]
        require(len(used)>=300,'Too few nontarget proteins to verify sample identity')
        groups[label]=dict(n=len(used),membership_sha256=sha256('\n'.join(used).encode()).hexdigest(),
                           **map_channels(np.log2([raw[g] for g in used]),np.array([author[g] for g in used])))
    tr,va=groups['train'],groups['validate']
    identical=all(tr[k]==va[k] for k in ('raw_to_author_plex','raw_to_author_clock'))
    confirmed=identical and min(min(r) for r in va['matched_correlations'])>.4 and min(min(r) for r in tr['matched_correlations'])>.4
    return dict(verified=confirmed,**groups)


def aligned_log_intensities(raw,mapping):
    aligned={}
    for gene,profile in raw.items():
        out=np.full((3,10),np.nan)
        for a,b in enumerate(mapping['train']['raw_to_author_plex']):
            for i,j in enumerate(mapping['train']['raw_to_author_clock'][a]):
                if profile[a,i]>0:
                    out[b,j]=log2(profile[a,i])
        aligned[gene]=out
    return aligned


def registry(directory):
    from forecast_tgfb_emt_protein import WORKBOOK_SHA
    from score_flat90_transfer import ROOT

    workbook=directory/'WCP-companion.xlsx'
    recovery=read_json(directory/'PRIDE-recovered.json')
    raw_file=directory/'proteinGroups_XX.txt'
    require(sha(workbook)==WORKBOOK_SHA and sha(raw_file)==recovery['members'][raw_file.name]['sha256'],
            'Unauthenticated whole-proteome source')
    plan=ROOT/'docs/TGFB_BOSTON_PROTEIN_TRANSFER_PLAN.md'
    arms={}
    for variant in ('direct','delayed'):
        path=RESULTS/f'tgfb_boston_total_proteins_{variant}.json.gz'
        f=read_json(path)
        require(f['plan_sha256']==sha(plan) and f['source_sha256']==WORKBOOK_SHA and f['integrated']['variant']==variant,
                'Forecast is inconsistent with enrollment')
        require(set(f['whole_protein_symbols'])==set(GENES)-set(f['shared_pools']),'Whole-protein identity mismatch')
        arms[variant]=sha(path)
    return dict(plan_sha256=sha(plan),forecasts=arms,workbook=sha(workbook),raw_protein_groups=sha(raw_file),
                raw_receipt_sha256=sha(directory/'PRIDE-recovered.json'))


def model_projections(arms,genes,hour,dose,reference):
    quantities={}
    synthesis={}
    for variant,forecast in arms.items():
        integrated=forecast['integrated']
        i=integrated['minutes'].index(60*hour)
        treated=integrated['arms'][str(float(dose))]
        control=integrated['arms']['0.0'] if reference=='matched' else treated
        j=i if reference=='matched' else 0
        quantities[variant]={g:log2(treated['protein_nmol'][g][i]/control['protein_nmol'][g][j]) for g in genes}
        synthesis[variant]={}
        for g in GENES:
            p=integrated['state_names'].index(g+'_meter')
            accumulated=treated['metabolic_states'][i][p]-treated['metabolic_states'][0][p]
            vehicle=integrated['arms']['0.0']['metabolic_states']
            basal=vehicle[i][p]-vehicle[0][p]
            require(min(accumulated,basal)>0,'Nonpositive accumulated translation')
            synthesis[variant][g]=dict(treated_completed_chains_mol_per_cell=accumulated,vehicle_completed_chains_mol_per_cell=basal,
                                       synthesis_contrast_log2=log2(accumulated/basal))
    return quantities,synthesis


def score(directory,seal_path,seal,release_forecast,release_sha):
    require(sha(seal_path)==seal and read_json(seal_path)==registry(directory),'Unsealed Boston forecast or physical source')
    closed={'MYC'}
    if release_forecast is not None:
        require(release_sha is not None and sha(release_forecast)==release_sha, 'Missing separately signed MYC release')
        closed=set()
    author,ambiguous=parsed_wcp(directory/'WCP-companion.xlsx',closed)
    raw,identities,raw_ambiguous=raw_wcp(directory/'proteinGroups_XX.txt',closed)
    bound=channel_identity(author,raw)
    excluded=set(GENES)
    sources={'author':author}
    if bound['verified']:
        aligned=aligned_log_intensities(raw,bound)
        sources['corrected_TMT_log2']=aligned
        baseline=np.nanmedian(np.array([v for g,v in aligned.items() if g not in excluded]),axis=0)
        sources['corrected_TMT_median_centered']={g:v-baseline for g,v in aligned.items()}
    forecasts={variant:read_json(RESULTS/f'tgfb_boston_total_proteins_{variant}.json.gz') for variant in ('direct','delayed')}
    gene_ids=set(forecasts['direct']['whole_protein_symbols'])-closed
    data={}
    coverage={}
    for g in GENES:
        if g not in closed:
            coverage[g]=dict(author_unique_group=g in author, raw_unique_group=g in raw,
                             native_total=g in gene_ids, identification=identities.get(g))
    for hour in (4,24):
        index=TIMES.index(hour)
        data[hour]={}
        for source,records in sources.items():
            measured={g:(records[g][:,index]-records[g][:,0]).tolist() for g in GENES if g not in closed and g in records
                      and np.isfinite(records[g][:,[index,0]]).all()}
            groups={g:v for g,v in measured.items() if g in gene_ids}
            entry=dict(all_measurable_chain_genes=measured,stock={})
            if groups:
                for dose,ref in [(400.,'matched'),(400.,'own_initial'),(200.,'matched')]:
                    predictions,synthesis=model_projections(forecasts,list(groups),hour,dose,ref)
                    entry['stock'][f'{dose:g}_{ref}']=dict(**paired_stock_score(groups,predictions),predicted_log2=predictions)
                    if dose==400 and ref=='matched':
                        entry['separate_completed_chains']=synthesis
            data[hour][source]=entry
    return dict(seal_sha256=seal,additional_MYC_forecast_sha256=release_sha,closed_symbols=sorted(closed),
                channel_reconstruction=bound,coverage=coverage,authors_ambiguous_target_groups=sorted(set(ambiguous)&excluded),
                raw_ambiguous_target_groups=sorted(set(raw_ambiguous)&excluded),hours=data,scorer_sha256=sha(Path(__file__)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['seal','score'])
    parser.add_argument('directory',type=Path)
    parser.add_argument('--seal')
    parser.add_argument('--myc-release',type=Path)
    parser.add_argument('--myc-sha')
    options=parser.parse_args()
    seal_path=RESULTS/'tgfb_boston_wcp_forecasts_seal.json'
    if options.mode=='seal':
        path=seal_path
        save(path,registry(options.directory))
    else:
        tag='all' if options.myc_release else 'without_MYC'
        path=RESULTS/f'tgfb_boston_wcp_{tag}_transfer.json.gz'
        save(path,score(options.directory,seal_path,options.seal,options.myc_release,options.myc_sha))
    print(sha(path))
