"""Run the published 2025 DE-overlap operator on complete raw-derived H1 panels."""
import argparse
import ast
from contextlib import contextmanager
import importlib
from pathlib import Path
import sys
import tempfile
from zipfile import ZipFile

import numpy as np
import polars as pl
from scipy.stats import false_discovery_control

from competitive_crispri import dump,load
from competitive_luan import SIX

ANCHORS={'des':.09505113849605429,'pds':.5082,'mae':.0249575331993401}


@contextmanager
def official_functions(source):
    # Isolate the three unmodified lightweight submodules from the published wheel source.
    # The full package initializer imports unrelated model and embedding dependencies.
    with tempfile.TemporaryDirectory() as directory, ZipFile(source) as archive:
        folder=Path(directory)/'historical_eval_luan'
        for package in ('','_types','metrics'):
            (folder/package).mkdir(exist_ok=True)
            (folder/package/'__init__.py').touch()
        (folder/'_types/__init__.py').write_text('from ._de import DEComparison, DESortBy\n')
        for name in ('_types/_enums.py','_types/_de.py','metrics/_de.py'):
            member=next(x for x in archive.namelist() if x.endswith('/src/cell_eval/'+name))
            (folder/name).write_bytes(archive.read(member))
        sys.path.insert(0,directory)
        try:
            types=importlib.import_module('historical_eval_luan._types._de')
            metric=importlib.import_module('historical_eval_luan.metrics._de')
            # Use Arc's original component normalization functions for the three scoring directions.
            member=next(x for x in archive.namelist() if x.endswith('/src/cell_eval/_score.py'))
            functions=[fn for fn in ast.parse(archive.read(member)).body if isinstance(fn,ast.FunctionDef) and fn.name.startswith('_calc_norm_by_')]
            from numpy.typing import NDArray
            ns={'np':np,'NDArray':NDArray}
            exec(compile(ast.Module(body=functions,type_ignores=[]),member,'exec'),ns)
            yield types,metric,ns
        finally:
            sys.path.remove(directory)


def score(stats,raw,bulk,precision=None):
    if pl.__version__!='2.0.0':raise ValueError('Use the original Polars 2.0.0')
    original=load(bulk)
    corrections={}
    if precision is not None:
        with np.load(precision,allow_pickle=False) as archive:corrections={k:archive[k] for k in archive.files}
    with np.load(stats,allow_pickle=False) as data, official_functions(raw/'arc_cell_eval_066.zip') as (types,metric,ns):
        targets=data['targets'].tolist();genes=data['genes'].tolist()
        if targets!=original['targets']:raise ValueError('Bulk and DE perturbation axes differ')
        def frame(method):
            values=data['p_'+method].ravel()
            if corrections:values[corrections['i_'+method]]=corrections['p_'+method]
            if not np.isfinite(values).all():raise ValueError('Nonfinite p value')
            adjusted=false_discovery_control(values,method='bh')
            return pl.DataFrame({'target':np.repeat(targets,len(genes)),'feature':np.tile(genes,len(targets)),
                                 'p_value':values,'fdr':adjusted,'fold_change':data['fc_'+method].ravel()})
        real=frame('real');output={}
        for key in ['Luan_V5',*SIX,'centered_tail']:
            compared=types.initialize_de_comparison(real,frame(key))
            de=metric.de_overlap_metric(compared,k=None,metric='overlap',fdr_threshold=.05,sort_by=types.DESortBy.ABS_FOLD_CHANGE)
            ds=np.asarray([de[t] for t in targets])
            mean_key=key if key=='Luan_V5' else key+'_nonnegative'
            vals=original['metrics'][mean_key]
            summary=dict(des=float(ds.mean()),pds=vals['summary']['pds'],mae=vals['summary']['mae'])
            parts=[ns['_calc_norm_by_one'](summary[k],ANCHORS[k]) for k in ('des','pds')]
            parts.append(ns['_calc_norm_by_zero'](summary['mae'],ANCHORS['mae']))
            summary['historical_anchor_score']=float(np.maximum(0,parts).mean())
            output[key]=dict(summary=summary,per_target_des=ds.tolist())
            print(key,summary,flush=True)
        draws=np.random.default_rng(124488).integers(len(targets),size=(5000,len(targets)))
        def resample(key):
            item=original['metrics'][key if key=='Luan_V5' else key+'_nonnegative']
            sets=[np.asarray(x)[draws].mean(axis=1) for x in (output[key]['per_target_des'],item['pds'],item['mae'])]
            parts=[ns['_calc_norm_by_one'](values,ANCHORS[k]) for k,values in zip(('des','pds'),sets)]
            parts.append(ns['_calc_norm_by_zero'](sets[2],ANCHORS['mae']))
            return np.maximum(0,parts).mean(axis=0)
        baseline=resample('Luan_V5')
        for k,val in output.items():
            delta=np.asarray(val['per_target_des'])-output['Luan_V5']['per_target_des']
            val['paired_vs_luan']={'des_interval':np.quantile(delta[draws].mean(axis=1),[.025,.975]).tolist(),
                                   'aggregate_interval':np.quantile(resample(k)-baseline,[.025,.975]).tolist()}
    return dict(targets=targets,anchors=ANCHORS,methods=output,tests_per_fdr_family=len(targets)*len(genes))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ('stats','raw','bulk','out'):cli.add_argument(k,type=Path)
    cli.add_argument('--precision',type=Path)
    args=cli.parse_args();dump(args.out,score(args.stats,args.raw,args.bulk,args.precision))
