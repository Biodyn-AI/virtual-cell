"""Score the prospectively frozen historical scale correction alongside the complete primary field."""
import json
from pathlib import Path
import sys

import numpy as np
from repeat_p21_probability109_issue import checked,stream_packet
from repeat_p21_probability_review import remote
from repeat_turnover_16h_atlas115_receivers import verify_issue
from repeat_turnover_16h_atlas115_scores import metrics_program
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json


def review(studies,backup,repo):
    root,primary=verify_issue(studies,backup);area=root/'source_scale';receipt=json.loads((area/'verified.json').read_text())
    from create_recovery import signer_fingerprint,verify_signed_receipt
    snap=Path(receipt['snapshot']);verify_signed_receipt(snap,signer_fingerprint(backup/'signing/recovery_ed25519.pub'))
    inventory=checked(snap/'data/release.sha256',receipt['release']);dig={s[66:]:s[:64] for s in inventory.read_text().splitlines()}
    protected=checked(snap/'data/field.npz',dig['field.npz'])
    with np.load(protected) as b:
        ids=b['ids'][b['primary']];values=b['values'][b['primary']];names=b['names'].tolist()
    with np.load(root/'primary.npz') as pri:
        np.testing.assert_equal(pri['ids'],ids);base_names=pri['names'].tolist();base_pred=pri['values']
    tests=['scale_nominee','scale_unshrunk']
    methods=np.array(tests+base_names);pred=np.column_stack([*[values[:,names.index(s)] for s in tests],base_pred])
    adapter=studies/'2026-12-07-repeat-tabdpt-gpu/post_reboot/transport/remote_capacity.py';impl=metrics_program();panels={}
    old=json.loads((root/'results.json').read_text())['panels']
    for site in ('boston','colorado'):
        p=root/'outcomes'/(site+'.npz');r=json.loads(p.with_suffix('.json').read_text());checked(p,r['outcome'])
        with np.load(p) as b:
            pos={v:i for i,v in enumerate(b['ids'])};y=b['old_fraction'][[pos[g] for g in ids]]
        table=json.loads(remote(adapter,impl,'sensitivity',stream_packet(y=y,pred=pred,names=methods,draws=4096)))
        if table['observed']!=old['primary/'+site+'/native']['observed']:raise ValueError('Different native roster')
        for k in (base_names if table['observed'] else []):np.testing.assert_allclose(table['score'][k]['mae'],old['primary/'+site+'/native']['score'][k]['mae'],atol=2e-14,rtol=0)
        panels[site]=table
    dest=area/'results.json'
    save_json(dest,dict(sensitivity=True,source_release=receipt['release'],primary_release=primary['release'],sites=panels))
    save_json(repo/'results/repeat_turnover_16h_source_scale_external_summary.json',dict(sensitivity=True,all_results=digest(dest),
        sites={k:dict(n=v['observed'],gain=v.get('gain'),best=v.get('strongest'),uncertainty=v.get('uncertainty')) for k,v in panels.items()}))


if __name__=='__main__':review(*(Path(p).resolve() for p in sys.argv[1:4]))
