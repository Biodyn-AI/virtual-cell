"""Measure whether a donor laboratory's protein-specific errors transfer to another cell line."""
import inspect
import io
import json
from pathlib import Path
import sys
import warnings

import numpy as np
from scipy.stats import spearmanr
from repeat_p21_probability109_issue import checked,stream_packet
from repeat_p21_probability_review import remote
from repeat_turnover_16h_atlas115_scores import metrics_program
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json


def forecasts(methods,predicted,donor):
    if methods[0]!='matched/nominee' or predicted.shape!=(len(donor),len(methods)):
        raise ValueError('Different historical field or donor roster')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        target=np.nanmedian(donor,axis=1)
    available=np.isfinite(target)
    if not available.any():
        raise ValueError('The source has no measured proteins')
    residual=target[:,None]-predicted
    shift=np.median(residual[available],axis=0)
    residual[~available]=shift
    # The nominated predictor uses only same-gene donor evidence and the
    # historical kinetic forecast. Fallback uses the donor-wide median error.
    nominated=np.clip(predicted[:,0]+.5*(shift[0]+residual[:,0]),0,1)
    columns=[nominated,*predicted.T];names=['candidate',*['original/'+m for m in methods]]
    for weight in (0,.25,.5,.75,1):
        transfer=np.clip(predicted+(1-weight)*shift+weight*residual,0,1)
        for i,method in enumerate(methods):
            if i==0 and weight==.5:continue
            columns.append(transfer[:,i]);names.append(f'w{weight:g}/'+method)
    typical=np.median(target[available])
    columns.extend((np.full(len(target),typical),np.where(available,target,typical)))
    return names+['donor_median','donor_spectrum'],np.column_stack(columns)


def residual_similarity(boston,colorado,methods,predicted):
    def typical(matrix):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            return np.nanmedian(matrix,axis=1)
    first,second=typical(boston),typical(colorado);joint=np.isfinite(first)&np.isfinite(second)
    answer={}
    for name in ('nominee','matched/nominee','public/direct/tabicl/mean'):
        p=predicted[joint,methods.index(name)];a=first[joint]-p;b=second[joint]-p
        answer[name]=dict(observed=len(a),spearman=float(spearmanr(a,b).statistic),pearson=float(np.corrcoef(a,b)[0,1]),
                          median_boston=float(np.median(a)),median_colorado=float(np.median(b)))
    return answer


def run(root,repo):
    area=root/'historical_residuals';area.mkdir(exist_ok=True)
    spec=repo/'docs/repeat_turnover_16h_residual_transfer.md';field=root/'rank_marginal/field.npz'
    source=json.loads((root/'rank_marginal/issued.json').read_text());checked(field,source['field'])
    primary=json.loads((root/'results.json').read_text())
    adapter=root.parent/'2026-12-07-repeat-tabdpt-gpu/post_reboot/transport/remote_capacity.py'
    cultures={};physical={}
    with np.load(field) as f:ids,methods,values=f['ids'],f['names'],f['values']
    for site in ('boston','colorado'):
        file=root/'outcomes'/(site+'.npz');checked(file,primary['sources'][site]['target'])
        with np.load(file) as s:
            index={g:i for i,g in enumerate(s['ids'])}
            cultures[site]=s['old_fraction'][[index[g] for g in ids]];physical[site]=s['cultures'].tolist()
    src='import warnings,sys,io,json\nimport numpy as np\nfrom scipy.stats import spearmanr\n'
    original_summary=json.loads(remote(adapter,src+inspect.getsource(residual_similarity)+"""
with np.load(io.BytesIO(sys.stdin.buffer.read())) as b:
 print(json.dumps(residual_similarity(b['boston'],b['colorado'],b['methods'].tolist(),b['predicted'])))
""",'similarity',stream_packet(**cultures,methods=methods,predicted=values)))
    sites={}
    for receiver,donor in [('boston','colorado'),('colorado','boston')]:
        target=area/(receiver+'_forecast.npz');metadata=target.with_suffix('.json')
        if not metadata.exists():
            program=src+inspect.getsource(forecasts)+"""
with np.load(io.BytesIO(sys.stdin.buffer.read())) as b:
 names,p=forecasts(b['methods'].tolist(),b['predicted'],b['donor'])
 out=io.BytesIO();np.savez_compressed(out,names=np.array(names),values=p,ids=b['ids']);sys.stdout.buffer.write(out.getvalue())
"""
            payload=stream_packet(ids=ids,methods=methods,predicted=values,donor=cultures[donor])
            raw=remote(adapter,program,'issue',payload)
            with np.load(io.BytesIO(raw)) as out:
                np.testing.assert_equal(out['ids'],ids)
                if out['values'].shape!=(1024,530) or len(set(out['names']))!=530:raise ValueError('Different comparator roster')
            target.write_bytes(raw)
            save_json(metadata,dict(output=digest(target),field=digest(field),donor=primary['sources'][donor]['target'],
                                    protocol=digest(spec),implementation=digest(Path(__file__))))
        note=json.loads(metadata.read_text());checked(target,note['output'])
        if note['donor']!=primary['sources'][donor]['target'] or note['protocol']!=digest(spec):raise ValueError('Different donor or protocol')
        with np.load(target) as f:names,pred=f['names'],f['values']
        both=np.isfinite(cultures[donor]).any(1)&np.isfinite(cultures[receiver]).any(1)
        sites[receiver]={}
        for label,valid in [('enrolled',np.ones(len(ids),bool)),('joint',both)]:
            out=area/(receiver+'_'+label+'.json')
            if not out.exists():
                stats=json.loads(remote(adapter,metrics_program(),'metrics',stream_packet(y=cultures[receiver][valid],pred=pred[valid],names=names,draws=4096)))
                save_json(out,dict(donor=donor,receiver=receiver,protocol=digest(spec),forecast=note['output'],
                                   target=primary['sources'][receiver]['target'],score=stats))
            report=json.loads(out.read_text());score=report['score']
            if report['forecast']!=note['output'] or report['target']!=primary['sources'][receiver]['target']:raise ValueError('Forecast score mismatch')
            nominee=score['score']['candidate']['mae']
            sites[receiver][label]=dict(observed=score['observed'],methods=len(names),mae=nominee,
                rank=1+sum(v['mae']<nominee-1e-12 for v in score['score'].values()),strongest=score['strongest'],
                strongest_mae=score['score'][score['strongest']]['mae'],gain=score['gain'],
                interval=score['uncertainty']['culture_and_gene']['strongest_interval95'],full=digest(out))
    summary=dict(protocol=digest(spec),historical=True,sites=sites,physical=physical,residual_similarity=original_summary)
    save_json(area/'summary.json',summary);save_json(repo/'results/repeat_turnover_16h_residual_transfer.json',summary)


if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
