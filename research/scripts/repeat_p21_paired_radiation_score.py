"""Bind every forecast before projecting held readouts and report acquisition-conditional uncertainty."""
import argparse
import json
from pathlib import Path
import numpy as np
from repeat_p21_paired_radiation_source import PANELS,read
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json,save_npz

NOMINEE='blend_driven'
PAIRS={
    'challenger_p53':(NOMINEE,'blend_flat'), 'challenger_cell_identity':(NOMINEE,'blend_shuffled'),
    'challenger_clearance':(NOMINEE,'blend_fixed_clearance'), 'challenger_recent_p53':(NOMINEE,'blend_level_only'),
    'complete_p53_ablation':(NOMINEE,'blend_no_p53'),'complete_identity_ablation':(NOMINEE,'blend_shuffled_both'),
    'sheng_native_protein':('sheng_3b_harmonic_affine','sheng_3b_constant_affine'),
    'sheng_historical_choice':('sheng_selected_harmonic','sheng_selected_constant'),
    'reyes_native_protein':('reyes_protein_persist_affine','reyes_protein_constant_affine'),
    'reyes_plotted_transcript':('reyes_transcript_persist_affine','reyes_transcript_constant_affine'),
}
KINDS=('model','sheng','reyes','chronos2_p21','chronos2_both','chronos3_p21','chronos3_both')
DEGRON_PAIRS={f'degron_{state}':(f'degron_{state}_intact',f'degron_{state}_disabled') for state in ('mixture','selected','g1s','blend')}


def public_terminal(b,ids,allow_small=False):
    q=np.asarray(b['quantiles']);last=b['step6_quantiles'];full=b['full_quantiles'];n=len(ids)
    if not allow_small and len(q) not in (21,103):raise ValueError('Unexpected public quantile grid')
    if full.shape==(n,len(q),6):expected=full[:,:,-1]
    elif full.shape==(n,6,len(q)):expected=full[:,-1,:]
    else:raise ValueError('Missing physical horizon')
    if not np.array_equal(expected,last) or not np.isfinite(full).all() or not np.array_equal(ids,b['ids']) or b['names'].tolist()!=['median','central_mean']:raise ValueError('Native terminal extraction')
    median=np.flatnonzero(np.isclose(q,.5,atol=1e-7));selected=(q>=.1-1e-7)&(q<=.9+1e-7)
    if len(median)!=1 or not selected.any():raise ValueError('Improper central functional')
    # The original code uses one contiguous float32 row at a time for this average.
    means=np.array([v[selected].astype('f4').mean() for v in last]);calc=np.column_stack([last[:,median[0]],means]);np.testing.assert_allclose(b['values'],calc,rtol=3e-6,atol=1e-6)


def freeze(folder,source_names=None):
    with_degron=source_names is None
    if with_degron:source_names=('registration.md','public_registration.md','source_qualification.md','native_registration.md','reyes_registration.md','degron_registration.md','earlier.json','harvard_wt_fields.json','harvard_wt_fields.npz')
    earlier=json.loads((folder/'earlier.json').read_text());files={};roster=None;extra_names=[]
    for g,record in earlier.items():
        packet=folder/(g+'_early.npz')
        if digest(packet)!=record['packet']:raise ValueError(g)
        with np.load(packet,allow_pickle=False) as x:ids=x['ids']
        names=[];scores=[]
        for kind in KINDS:
            public=kind.startswith('chronos');f=(folder/'public' if public else folder)/(g+'_'+kind+'.npz');side=f.with_suffix('.json');cert=json.loads(side.read_text());value=digest(f)
            if cert['output_sha256' if public else 'sha256']!=value or cert['packet_sha256' if public else 'packet']!=record['packet']:raise ValueError((g,kind))
            with np.load(f,allow_pickle=False) as b:
                if not np.array_equal(ids,b['ids']):raise ValueError(g)
                if public:public_terminal(b,ids)
                values=b['values'];labels=b['names'].tolist();names.extend([kind+'/'+n if public else n for n in labels]);scores.append(values)
                if values.shape!=(len(ids),len(labels)) or not np.isfinite(values).all():raise ValueError(g)
            files[str(f.relative_to(folder))]=value;files[str(side.relative_to(folder))]=digest(side)
        if len(set(names))!=122 or (roster is not None and roster!=names):raise ValueError('Full 122-method roster differs')
        roster=names;out=folder/(g+'_frozen.npz');save_npz(out,dict(ids=ids,names=np.array(names),values=np.column_stack(scores)))
        files[out.name]=digest(out);files[packet.name]=digest(packet)
        if with_degron:
            path=folder/(g+'_degron.npz');side=path.with_suffix('.json');cert=json.loads(side.read_text())
            expected=(record['packet'],digest(path),files[g+'_model.npz'],digest(folder/'degron_registration.md'))
            if tuple(cert[k] for k in ('packet','sha256','direct_source','registration'))!=expected:raise ValueError((g,'unverified degron bank'))
            with np.load(path,allow_pickle=False) as b:
                np.testing.assert_array_equal(ids,b['ids']);additional=b['names'].tolist()
                if set(additional)!={n for pair in DEGRON_PAIRS.values() for n in pair} or (extra_names and additional!=extra_names):raise ValueError('Changed degron roster')
                if b['values'].shape!=(len(ids),8) or not np.isfinite(b['values']).all():raise ValueError(g)
                extra_names=additional
            files[path.name]=digest(path);files[side.name]=digest(side)
    for key in source_names:files[key]=digest(folder/key)
    additions=dict(expanded_roster=roster+extra_names,degron_pairs=DEGRON_PAIRS) if with_degron else {}
    save_json(folder/'issue_manifest.json',dict(files=files,roster=roster,nominee=NOMINEE,pairs=PAIRS,**additions))


def summarize(error,raw,names,pairs,repeats=2000):
    n=len(error);means=error.mean(axis=0);rawmeans=raw.mean(axis=0);idx=names.index(NOMINEE);others=np.flatnonzero(np.arange(len(names))!=idx);best=others[means[others].argmin()]
    rng=np.random.default_rng(82026);draw=[]
    for k in range(0,repeats,64):
        weights=rng.multinomial(n,np.full(n,1/n),size=min(64,repeats-k));draw.append((weights@error)/n)
    boot=np.vstack(draw);ci=lambda v:np.percentile(v,[2.5,97.5],axis=0);gain=boot-boot[:,idx,None];interval=ci(gain);uncert=ci(boot)
    methods={name:dict(normalized=float(means[i]),native=float(rawmeans[i]),loss_95=uncert[:,i].tolist(),competitor_minus_nominee_95=interval[:,i].tolist()) for i,name in enumerate(names)}
    contrasts={}
    for label,(on,off) in pairs.items():
        a=names.index(on);b=names.index(off);contrasts[label]=dict(driven=on,ablated=off,gain=float(means[b]-means[a]),paired_95=ci(boot[:,b]-boot[:,a]).tolist())
    return dict(n_units=n,rank=1+int(np.sum(means<means[idx])),strongest=names[best],normalized=float(means[idx]),gain_over_strongest=float(means[best]-means[idx]),reselected_gain_95=ci(boot[:,others].min(axis=1)-boot[:,idx]).tolist(),methods=methods,paired=contrasts)


def genotype_contrast(wild_type,mutant):
    """Conditional independent-cell interval for the difference between the two recorded lines."""
    rng=np.random.default_rng(82027);samples=[]
    for contrasts in (wild_type,mutant):
        samples.append(np.concatenate([rng.choice(contrasts,(40,len(contrasts)),replace=True).mean(axis=1) for _ in range(50)]))
    return dict(wild_type_minus_mutant=float(wild_type.mean()-mutant.mean()),conditional_95=np.percentile(samples[0]-samples[1],[2.5,97.5]).tolist(),between_preparation_95=None)


def score(folder):
    restore=json.loads((folder/'issue_restore.json').read_text());manifest=folder/'issue_manifest.json'
    if digest(manifest)!=restore['issue_manifest']:raise ValueError('Held readout requires authenticated issue')
    inventories=json.loads(manifest.read_text());files=inventories['files'];report={};gains={}
    for n,v in files.items():
        if digest(folder/n)!=v:raise ValueError(n)
    for g,(lab,_,_) in PANELS.items():
        source,signals=read(folder.parent,g,np.array([22]),['p21']);all_values=signals['p21'][:,0]
        with np.load(folder/(g+'_early.npz'),allow_pickle=False) as x,np.load(folder/(g+'_frozen.npz'),allow_pickle=False) as p:
            if not np.array_equal(x['ids'],p['ids']):raise ValueError(g)
            indices=x['source_row'];ix=np.searchsorted(source,indices)
            if not np.array_equal(source[ix],indices):raise ValueError('Reordered source rows')
            target=all_values[ix];observed=np.isfinite(target)
            if lab=='harvard':observed&=target!=-1
            out=folder/(g+'_outcomes.npz');save_npz(out,dict(ids=x['ids'],target=np.where(observed,target,np.nan),observed=observed))
            width=np.ptp(np.percentile(x['early'],[10,90],axis=1),axis=0);nonzero=width[width>0];floor=max(1e-10,.1*np.median(nonzero)) if len(nonzero) else 1.
            names=p['names'].tolist();raw=abs(p['values'][observed]-target[observed,None]);err=raw/np.maximum(width[observed,None],floor);row=summarize(err,raw,names,PAIRS);row.update(issued=len(target),observed=int(sum(observed)),floor=float(floor),outcome=digest(out),preparations=1,between_preparation_95=None)
            with np.load(folder/(g+'_degron.npz'),allow_pickle=False) as d:
                add=d['names'].tolist();combined=names+add
                if combined!=inventories['expanded_roster']:raise ValueError(g)
                extra_raw=abs(d['values'][observed]-target[observed,None]);all_raw=np.column_stack((raw,extra_raw));all_error=all_raw/np.maximum(width[observed,None],floor)
                row['expanded_130']=summarize(all_error,all_raw,combined,DEGRON_PAIRS)
                on,off=DEGRON_PAIRS['degron_mixture'];gains[g]=all_error[:,combined.index(off)]-all_error[:,combined.index(on)]
            if g=='harvard_wt':
                f=np.load(folder/'harvard_wt_fields.npz',allow_pickle=False);np.testing.assert_array_equal(f['ids'],x['ids']);labels=f['fields'][observed];levels=np.unique(labels[labels!='']);early_levels=np.unique(f['fields'][f['fields']!='']);
                if len(levels) and np.array_equal(levels,early_levels):
                    fe=np.stack([err[labels==v].mean(axis=0) for v in levels]);fr=np.stack([raw[labels==v].mean(axis=0) for v in levels]);secondary=summarize(fe,fr,names,PAIRS);secondary.update(fields=levels.tolist(),issued=int((f['fields']!='').sum()),observed=int((labels!='').sum()));row['documented_field_subset']=secondary
            report[g]=row
    interaction={t:genotype_contrast(gains['darmstadt_wt_'+t],gains['darmstadt_pip_'+t]) for t in ('20','24')}
    save_json(folder/'held_results.json',dict(nominee=NOMINEE,methods=122,expanded_methods=130,issue=digest(manifest),groups=report,genotype_interaction=interaction))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=('freeze','score'));parser.add_argument('folder',type=Path);args=parser.parse_args();(freeze if args.mode=='freeze' else score)(args.folder)
