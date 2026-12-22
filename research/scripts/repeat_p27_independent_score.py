"""Compare the F99 nominee with both native external cycle models on the same held outcomes."""
import json
from pathlib import Path
import sys
import numpy as np
from repeat_p27_score import receive
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json


def review(folder,adapter):
    source=folder.parent/'p27_local_rank_99'
    rows={}
    for site in ('unc','cambridge'):
        if not (folder/(site+'_estimates.json')).exists():receive(source,site,adapter,False,folder)
        estimates=json.loads((folder/(site+'_estimates.json')).read_text())
        primary=json.loads((source/(site+'_estimates.json')).read_text())
        for name,stat in primary['methods'].items():
            for measure in ('spearman','mae','concordance','pearson_of_ranks_95','nominee_minus_method_95'):
                np.testing.assert_allclose(estimates['methods'][name][measure],stat[measure],rtol=0,atol=2e-13)
        rows[site]=estimates
    tail=all(row['gap']>1e-13 for row in rows.values())
    if tail:
        for site in rows:
            if not (folder/(site+'_familywise.json')).exists():receive(source,site,adapter,True,folder)
    save_json(folder/'held_results.json',dict(primary=digest(source/'held_results.json'),issue=digest(folder/'issue_restore.json'),
             candidates=133,nominee='intact_blend',additional=32,tail=tail,groups=rows))


if __name__=='__main__':review(Path(sys.argv[1]),Path(sys.argv[2]))
