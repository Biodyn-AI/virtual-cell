"""Audit forecast hashes, independent inference replays, and a concise multi-assay scorecard."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def audit(folder):
    report={'mcf7':{},'mcf10a':{},'coupling':{},'inference_replay':{}}
    def read(name):
        return json.loads((folder/name).read_text())
    for name in ('primary','reserve','ed1d','ed1e','ed1f','fig5','ed10c','pack4c','packs4d'):
        lineage=name in ('primary','reserve')
        legacy=name in ('ed1d','ed1e','ed1f')
        model='state_stack' if lineage else 'conditional_stack' if legacy else 'conditional_horizon'
        path=folder/f"{name}_{'forecasts' if lineage else 'predictions'}.npz"
        score=read(name+'_scores.json')
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest==read(name+'_seal.json')['forecast_sha256' if lineage else 'predictions']
        held, bank=np.load(folder/(name+'_outcomes.npz')),np.load(path)
        fields=('names','families') if lineage else ('ids','groups')
        for field in fields:np.testing.assert_array_equal(held[field],bank[field])
        idx=list(bank['methods']).index(model)
        abs_error=np.abs(bank['p'][idx]-held['y']).mean(1)
        if lineage:
            clock=np.load(folder/f'{name}_pilots.npz')['x'][:,6]
            for condition,summary in score.items():
                sample=np.isfinite(abs_error)&((clock>=0)==(condition=='cobalt'))
                group=held['families'][sample]
                error=np.mean([abs_error[sample][group==g].mean() for g in np.unique(group)])
                assert abs(error-summary['mae'][model])<1e-12
                competitors={k:v for k,v in summary['mae'].items() if k!=model}
                best=min(competitors,key=competitors.get)
                report['mcf7'][name+' '+condition]={'roots':int(len(np.unique(group))),'complete_windows':int(sample.sum()),
                     'mae':float(error),'strongest':best,'strongest_mae':competitors[best],'comparisons':summary['contrasts']}
        else:
            samples=np.isfinite(abs_error)
            groups=held['groups'][samples]
            losses=[abs_error[samples][groups==g].mean() for g in np.unique(groups)]
            error=np.mean(losses);assert abs(error-score['assay_mean'][model])<1e-12
            competitors={k:v for k,v in score['assay_mean'].items() if k!=model}
            best=min(competitors,key=competitors.get)
            report['mcf10a'][name]={'complete':int(samples.sum()),'reference':int(len(np.unique(groups))*12),
                'arms':len(np.unique(groups)),'model':model,'mae':float(error),'strongest':best,'strongest_mae':competitors[best],
                'ci95_gain_to_strongest':score['ci95'],'persistence':competitors['persistence'],'historical_min12':competitors['old_calibrated_blend']}
            if name in ('pack4c','packs4d'):
                drug=[v for g,v in score['arms'].items() if 'dmso' not in g]
                report['mcf10a'][name]['drug_only_sensitivity']={k:float(np.mean([v['mae'][k] for v in drug])) for k in (model,'local_median')}
        if name in ('reserve','ed1e','ed10c','pack4c'):
            replay=np.load(folder/('replay_'+name+'.npz'))
            np.testing.assert_array_equal(replay['ids'],held[fields[0]])
            np.testing.assert_allclose(replay['p'],bank['p'][idx],atol=1e-12,rtol=0)
            report['inference_replay'][name]={'checked_predictions':int(replay['p'].size),
                                               'max_abs_difference':float(abs(replay['p']-bank['p'][idx]).max())}
    for family,panels,method in [('apc',('apc3j','apc3l','apc5m'),'recipient_gate'),
                                 ('rpe',('rpegeminin','rpepip','rpecdc6','rpep21','rpecdc25a'),'scaled_conditional_horizon'),
                                 ('phase',('phase_cdk2','phase_p21','phase_cdc25a'),'aligned_stack')]:
        report[family]={}
        for panel in panels:
            path=folder/f'{panel}_predictions.npz'
            assert read(panel+'_seal.json')['predictions']==hashlib.sha256(path.read_bytes()).hexdigest()
            score=read(panel+'_scores.json')
            bank=np.load(path);held=np.load(folder/f'{panel}_outcomes.npz')
            for field in ('ids','groups'):np.testing.assert_array_equal(held[field],bank[field])
            idx=list(bank['methods']).index(method)
            errors=np.abs(held['y']-bank['p'][idx]).mean(1)
            kept=np.isfinite(errors);groups=held['groups'][kept]
            mae=np.mean([errors[kept][groups==g].mean() for g in np.unique(groups)])
            assert abs(mae-score['assay_mean'][method])<1e-10
            competing={k:v for k,v in score['assay_mean'].items() if k!=method}
            best=min(competing,key=competing.get)
            report[family][panel]={'model':method,'mae':float(mae),'competing':best,'competing_mae':competing[best],
                 'interval_gain':score['ci95'],'complete':int(kept.sum()),'eligible':len(errors),
                 'available_per_horizon':np.isfinite(held['y']).sum(0).tolist(),
                 'other_prespecified':{k:v for k,v in competing.items() if k in ('conditional_horizon','local_median','persistence',
                     'raw_conditional_horizon','scaled_recipient_gate','scaled_conventional_gate','raw_local_median','full_velocity',
                     'recipient_stack','shared_stack','mitogen_clock_stack','aligned_change_ridge','aligned_level_ridge')}}
            if family=='apc':
                prior=read(panel+'_prior_scores.json')
                report[family][panel]['prior_gain']=prior['strongest_gain']
                report[family][panel]['prior_gain_ci95']=prior['ci95']
    for assay in ('apc3j','rpegeminin','phase_p21'):
        filename=assay+'_predictions.npz'
        original,replayed=(folder/filename,folder/'numerical_replay'/filename)
        original_hash=hashlib.sha256(original.read_bytes()).hexdigest()
        assert original_hash==hashlib.sha256(replayed.read_bytes()).hexdigest()
        with np.load(original) as bank:
            report['inference_replay'][assay]={'checked_predictions':int(bank['p'].size),'max_abs_difference':0.,
                                              'identical_file_sha256':original_hash}
    report['phase_overlap']=read('phase_overlap.json')
    path=folder/'coupling_forecasts.npz'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==read('coupling_seal.json')['predictions']
    f=np.load(path);y=np.load(folder/'coupling_held.npy')
    for name,p in zip(f['methods'],f['p']):
        summary=read('coupling_scores.json')[name]
        np.testing.assert_allclose(abs(y-p[:,None]).mean(),summary['mae'],rtol=0,atol=1e-12)
        report['coupling'][str(name)]=summary
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('folder',type=Path)
    parser.add_argument('report',type=Path);a=parser.parse_args()
    a.report.write_text(json.dumps(audit(a.folder),indent=2)+'\n')
