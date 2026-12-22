"""Freeze cell-conditioned concentration responses from prior RNA studies, independent of receivers."""
import argparse
import csv
import gzip
import json
from hashlib import sha256
from pathlib import Path
import re

import numpy as np
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.spatial.distance import pdist

from competitive_perturb_score import relative_occupancy
from lineage_clock import load, save
from rb_rna_clock import checked


def effective_concentration(low,high):
    low,high=np.asarray(low),np.asarray(high)
    stable=np.isfinite(low)&np.isfinite(high)&(abs(high)>=.5)
    if not stable.any(): raise ValueError('No adequate high-dose donor response')
    ratio=float(np.median(low[stable]/high[stable]))
    ratio=np.clip(ratio,relative_occupancy(.3,3.,10.),relative_occupancy(.3,3.,.01))
    return float(.9*(1-ratio)/(3*ratio-.3))


def donor_response(profile,dose,hour,nearest=False):
    levels=np.array([.3,3.])
    if dose<=0 or hour<0: raise ValueError('Positive dose and nonnegative clock required')
    values=[]
    for concentration in levels:
        row=profile['0.3' if concentration==.3 else '3']
        values.append(np.interp(hour,[0.,6.,24.],[0.,row['6'],row['24']]))
    if nearest: return float(values[np.argmin(np.abs(np.log(dose/levels)))])
    return float(np.interp(np.log(dose),np.log(levels),values))


def forecast_gene(native,profile,dose,hour,effective):
    adjusted=float(native*relative_occupancy(dose,.5,effective))
    if profile is None:
        return dict(native=float(native),line_adjusted=adjusted,matched_donor=None,blend=adjusted)
    donor=donor_response(profile,dose,hour)
    return dict(native=float(native),line_adjusted=adjusted,matched_donor=donor,blend=(adjusted+donor)/2.)


def freeze(raw, refs, prnet, exported):
    net=load(prnet); landmark=set(net['predictions']['0.5']['prnet'])
    base=json.loads((exported/'MCF7-forecast.json').read_bytes())
    genes=sorted(landmark|set(base['gene_order']))
    with gzip.open(raw/'Homo_sapiens.gene_info.gz','rt') as stream:
        gene_ids={}
        for row in csv.DictReader(stream,delimiter='\t'):
            if row['#tax_id']=='9606' and row['Symbol'] in genes:
                links=[v.split(':')[1] for v in row['dbXrefs'].split('|') if v.startswith('Ensembl:ENSG')]
                if len(links)==1: gene_ids[row['Symbol']]=links[0]
    pinned=json.loads((refs/'flat90_gupta_stock_freeze.json').read_bytes())
    gene_ids.update(pinned['target_ids']);gene_ids['MYC']='ENSG00000136997'
    symbols={v:k for k,v in gene_ids.items()}
    if len(symbols)!=len(gene_ids): raise ValueError('Ambiguous Ensembl mapping')
    filename='GSE99116_RPKM_acute.csv.gz'
    with gzip.open(checked(raw,filename),'rt') as stream:
        table=csv.reader(stream)
        header=next(table)[1:]
        expression={symbols[r[0]]:np.asarray(r[1:],float) for r in table if r[0] in symbols}
    conditions={}
    for col,name in enumerate(header):
        match=re.fullmatch(r'([^_]+)_([^_]+)_([.\d]+)_(\d+)(?:_rep\d+)?',name)
        if match: conditions.setdefault(match.groups(),[]).append(col)
    names=sorted(k for k in conditions if k[1]!='Control' and (k[0],'Control','0',k[3]) in conditions)
    curves={line:{} for line in ('MCF7','T47D')}; signatures={}
    for gene,values in expression.items():
        # Center each external condition against its own cell line and time.
        sig=[]
        for cell,drug,dose,hour in names:
            ctrl=values[conditions[(cell,'Control','0',hour)]].mean()
            treated=values[conditions[(cell,drug,dose,hour)]].mean()
            sig.append(np.log2((treated+.1)/(ctrl+.1)))
        if np.std(sig)>0 and np.isfinite(sig).all():signatures[gene]=sig
        for cell in curves:
            curve={}
            for dose in ('0.3','3'):
                curve[dose]={}
                for hour in ('6','24'):
                    c=values[conditions[(cell,'Control','0',hour)]].mean()
                    t=values[conditions[(cell,'Palbociclib',dose,hour)]].mean()
                    if min(t,c)>=1:curve[dose][hour]=float(np.log2((t+.1)/(c+.1)))
            if all(len(x)==2 for x in curve.values()):curves[cell][gene]=curve
    effective={}
    for cell,bank in curves.items():
        selected=[bank[g] for g in sorted(landmark&bank.keys()) if abs(bank[g]['3']['24'])>=.5]
        effective[cell]=dict(concentration_uM=effective_concentration([r['0.3']['24'] for r in selected],[r['3']['24'] for r in selected]),n=len(selected))
    shared=sorted(landmark&set(base['gene_order'])&signatures.keys())
    groups=cut_tree(linkage(pdist(np.asarray([signatures[g] for g in shared]),metric='correlation'),
                            method='average'),n_clusters=6).ravel()
    return dict(cell_response=curves,effective_concentration=effective,
        correlation_groups={g:int(group) for g,group in zip(shared,groups)},n_donor_conditions=len(names),
        donor_sha256=sha256((raw/filename).read_bytes()).hexdigest(),shared_genes=shared)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for p in ('raw','results','prnet','exports','output'):cli.add_argument(p,type=Path)
    a=cli.parse_args();save(a.output,freeze(a.raw,a.results,a.prnet,a.exports))
