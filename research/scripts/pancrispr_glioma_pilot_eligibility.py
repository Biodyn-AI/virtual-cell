"""Verify the frozen glioma L200 eligibility criteria from gene and donor labels only."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import pandas as pd
from pancrispr_glioma_pilot_data import axes,shortage
from organoid_trplet import digest


def register(root):
    a=root/'analyses'
    s=root/'source-archives'
    directory=a/'2026-12-05-pancrispr-glioma-pilot'
    directory.mkdir(exist_ok=True)
    if (directory/'eligibility.json').exists():
        raise FileExistsError('Glioma eligibility already registered')
    raw=s/'2026-12-05-fresh-glioma'
    panel=s/'2026-12-05-pancrispr-landmark/L200_landmark_genes.csv'
    annotation=s/'organoid-fitness-published/Homo_sapiens.gene_info.gz'
    references={v.split(' (')[0]:re.search(r'\((\d+)\)',v)[1] for v in pd.read_csv(panel).feature}
    aliases=defaultdict(set)
    current=defaultdict(set)
    db=pd.read_csv(annotation,sep='\t',usecols=['GeneID','Symbol','Synonyms'],dtype=str,keep_default_na=False)
    for row in db.itertuples():
        current[row.Symbol].add(row.GeneID)
        for token in row.Synonyms.split('|'):
            if token!='-':
                aliases[token].add(row.GeneID)
    tables={}
    files={'panel':digest(panel),'nomenclature':digest(annotation)}
    for number,sheet in [(3,'Cluster_library_genelist_0619'),(4,'GBM5K_qBF'),(4,'GBM5K+TKO_qBF'),(6,'Sheet1')]:
        path=raw/f'assay_macleod_s{number}.xlsx'
        files[path.name]=digest(path)
        header,genes=axes(path,sheet,1,2)
        ids=[v for v in header.values() if re.fullmatch(r'(?:G|BT)[0-9]+R?',v)]
        exact=sorted(set(genes)&references.keys())
        extra={}
        for gene in set(genes)-set(exact):
            possible=current[gene] or aliases[gene]
            if len(possible)==1 and possible&set(references.values()):
                extra[gene]=next(iter(possible))
        tables[sheet]=dict(rows=len(genes),distinct_gene_labels=len(set(genes)),donors=ids,
            exact_landmarks=exact,unique_alias_landmarks=extra,eligible_landmarks=len(set(references[g] for g in exact)|set(extra.values())))
    primary=tables['GBM5K_qBF']
    reason=shortage(len(primary['donors']),primary['eligible_landmarks'],False)
    doc=dict(protocol='docs/pancrispr_glioma_pilot_plan.md',required_patients=20,required_landmarks=20,sources=files,
             sheets=tables,reason=reason,eligible=not bool(reason),numeric_outcomes_decoded=0)
    (directory/'eligibility.json').write_text(json.dumps(doc,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    register(parser.parse_args().root)
