"""Summarize how area varies with density in independently reconstructed Cambridge wells."""
from collections import defaultdict
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import spearmanr
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json


def review(source, recovery, output):
    receipt=json.loads(recovery.read_text())
    signed=Path(receipt['snapshot'])/'data/study/results.json'
    if digest(source)!=digest(signed):
        raise ValueError('Different measured well estimates')
    full=json.loads(source.read_text())
    diagnostics={}
    for line in ('HMEC','MCF7'):
        rows=[r for r in full['wells'] if r['line']==line]
        author=np.array([r['author'] for r in rows])
        revised=np.array([r['capped']['full'] for r in rows],float)
        plates=defaultdict(list)
        for i,row in enumerate(rows):
            plates[row['plate']].append(i)
        if any(len(w)!=2 for w in plates.values()):
            raise ValueError('Expected paired wells within each imaging plate')
        differences=np.array([[author[j,1]-author[i,1],revised[j,1]-revised[i,1]] for i,j in plates.values()])
        means=np.array([[author[g,1].mean(),revised[g,1].mean()] for g in plates.values()])
        diagnostics[line]=dict(
            author_area_vs_density=float(spearmanr(author[:,1],author[:,0]).statistic),
            reconstructed_area_vs_density=float(spearmanr(revised[:,1],revised[:,0]).statistic),
            plate_mean_area_agreement=float(spearmanr(*means.T).statistic),
            paired_well_direction_matches=int(np.sum(np.prod(differences,axis=1)>0)),
            paired_well_ties=int(np.sum(np.prod(differences,axis=1)==0)),plates=len(plates),
            author_area_10_50_90=np.quantile(author[:,1],[.1,.5,.9]).tolist(),
            reconstructed_area_10_50_90=np.quantile(revised[:,1],[.1,.5,.9]).tolist())
    save_json(output,dict(matched_well_results_sha256=digest(signed),release=receipt,
              comparisons=full['summary'],source_image_exceptions=full['unavailable_images'],
              area_diagnostic=diagnostics,diagnostic_status='Exploratory post-measurement review',
              held_p21_values_decoded=0))


if __name__=='__main__':
    review(*map(Path,sys.argv[1:]))
