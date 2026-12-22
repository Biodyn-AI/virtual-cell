"""Issue original univariate six-step Chronos distributions on the registered receiving cells."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json,save_npz


GROUPS=('harvard_2p5','darmstadt_wt','harvard_10','darmstadt_pip')


def masked_ids(ids):
    if len(set(ids))!=len(ids) or len(ids)<512:raise ValueError('Hash cohort needs 512 distinct eligible cells')
    return np.array(sorted(range(len(ids)),key=lambda i:hashlib.sha256(('F109|'+ids[i]).encode('ascii')).digest())[:512])


def prepare(root,repo):
    prior=root/'p21_probability_new_sources';stage=root/'p21_probability109';stage.mkdir(exist_ok=True)
    declared=json.loads((prior/'source_qualification.json').read_text());result={}
    plan=repo/'docs/repeat_p21_probability109_plan.md'
    for group in GROUPS:
        src=prior/(group+'_early.npz')
        previous=declared['groups'][group]
        if digest(src)!=previous['packet'] or previous['matches_prior_early_shape'] or previous['matches_other_condition_early_shape']:
            raise ValueError('Different or overlapping historical receiving cells')
        with np.load(src) as b:
            ids=b['ids'];take=masked_ids(ids);out=stage/(group+'_public_input.npz')
            save_npz(out,dict(ids=ids[take],early=b['early'][take],source_rows=b['source_rows'][take],hours=b['hours'],selected=take))
        result[group]=dict(source=digest(src),packet=digest(out),eligible=len(ids),matched=len(take),
                           target_hour=22,post_issue_observations=0,source_context=previous)
    save_json(stage/'public_inputs.json',dict(groups=result,registration=digest(plan),levels=9,native_horizons=6,held_measurements_read=0))


def issue(studies,engine):
    post=studies/'2026-12-07-repeat-tabdpt-gpu/post_reboot';old=post/'f82_original_chronos'
    root=studies/'2026-12-07-repeat-erk-akt-feasibility/p53';stage=root/'p21_probability109'
    sys.path.insert(0,str(old));sys.path.insert(0,str(studies.parent/'backups/2026-12-06-repeat-study'))
    from issue_paired import native,predict,validate
    native.here=old
    source=json.loads((stage/'public_inputs.json').read_text())
    model,levels,identity=native.model_from_original(engine)
    if len(levels)!={'chronos2':21,'chronos3':103}[engine]:raise ValueError('Different native grid')
    ref=root/'p21_paired_5gy';old_issue=json.loads((ref/'issue_manifest.json').read_text())
    checks={}
    for s in ('harvard_wt','darmstadt_wt_24'):
        bank=ref/'public'/(s+'_'+engine+'_p21.npz');old_input=ref/(s+'_early.npz')
        if digest(bank)!=old_issue['files'][str(bank.relative_to(ref))] or digest(old_input)!=old_issue['files'][old_input.name]:
            raise ValueError('Published physical reference changed')
        with np.load(old_input) as b,np.load(bank) as a:
            x=b['early'][:64]
            with native.shared_core():raw=predict(model,levels,x,np.zeros_like(x),'p21')
            np.testing.assert_equal(raw,a['full_quantiles'][:64]);checks[s]=int(raw.size)
    for group in GROUPS:
        path=stage/(group+'_public_input.npz');dest=stage/'public'/(group+'_'+engine+'.npz')
        if digest(path)!=source['groups'][group]['packet']:raise ValueError('Changed subset')
        with np.load(path) as b:ids=b['ids'];x=b['early']
        parts=[];receipts={}
        for start in range(0,len(ids),64):
            section=slice(start,start+64);block=stage/'public_raw'/engine/group/(str(start)+'.npz')
            if not block.is_file():
                with native.shared_core():raw=predict(model,levels,x[section],np.zeros_like(x[section]),'p21')
                with native.shared_core():again=predict(model,levels,x[section],np.zeros_like(x[section]),'p21')
                validate(ids[section],levels,raw,ids[section],levels,again)
                save_npz(block,dict(ids=ids[section],quantiles=levels,native=raw,repeat=again,packet=digest(path),
                                    original=identity['original_checkpoint']))
            with np.load(block) as b:
                np.testing.assert_equal(b['packet'],digest(path));np.testing.assert_equal(b['original'],identity['original_checkpoint'])
                validate(ids[section],levels,b['native'],b['ids'],b['quantiles'],b['repeat']);parts.append(b['native'])
            receipts[block.name]=digest(block)
        cube=np.concatenate(parts);save_npz(dest,dict(ids=ids,quantiles=levels,full_quantiles=cube,terminal=cube[:,:,5]))
        save_json(dest.with_suffix('.json'),dict(packet=digest(path),bank=digest(dest),registration=source['registration'],reference=checks,
            weights=identity,source=digest(Path(__file__)),native_wrapper=digest(old/'issue_paired.py'),chunks=receipts,
            rows=len(ids),steps=6,quantiles=len(levels),repeated_values=cube.size,receiving_p53_values=0,held_p21_values=0))


if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare(Path(sys.argv[2]).resolve(),Path(sys.argv[3]).resolve())
    else:issue(Path(sys.argv[2]).resolve(),sys.argv[3])
