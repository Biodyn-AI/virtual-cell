"""Verify paired input identity, clean historical cells and independently derived forecast anchors."""
import argparse
import csv
import gzip
import json
from pathlib import Path
import numpy as np
from pancrispr_independent import entrez, archive_hash
from pancrispr_paired_model import STUDY


def official(folder,screens,genes):
    ordered = list(screens); grid = np.full((len(ordered),len(genes)),np.nan)
    row = {s:i for i,s in enumerate(ordered)}; column={g:i for i,g in enumerate(genes)}
    request=json.loads((folder/'requests.json').read_text()); seen=set()
    if set(request['samples'])!=set(ordered):raise ValueError('Wrong source screen set')
    for block in request['blocks']:
        f=folder/block['name']
        if archive_hash(f)!=block['sha256']:raise ValueError('Changed source file')
        with gzip.open(f,'rt') as stream:by_gene=json.load(stream)
        if seen.intersection(by_gene):raise ValueError('Duplicate source gene')
        for gene,values in by_gene.items():
            if set(values)!=set(row):raise ValueError('Unexpected response screens')
            grid[:,column[gene]]=[values[s] for s in ordered]
        seen.update(by_gene)
    if seen!=set(column):raise ValueError('Unexpected source genes')
    return grid.astype('f4')


def audit(root):
    a=root/'analyses'/STUDY;w=a/'clean_refit';src=root/'source-archives'/STUDY
    with np.load(w/'admitted_train.npz') as u, np.load(a/'inputs.npz') as q, np.load(w/'paired_forecasts.npz') as bank:
        held=set(q['patients']);controls=set(u['cpatients']);historic=set(u['patients']);receipt=json.loads((w/'paired_forecast_seal.json').read_text());registry=json.loads((a/'refit_training.json').read_text())
        if held&historic or not controls<=historic or set(registry['excluded_control_ids'])&set(u['cids']):raise ValueError('Overlap in test and training')
        matrices={m:i for i,m in enumerate(bank['methods'])};y=bank['forecasts'];pilot=u['pilot'];genes=u['genes'];k=len(pilot);libs=u['clibs'];recipient=q['library'];orig=u['cold'];track={}
        pos={s:i for i,s in enumerate(q['ids'])};requested=set()
        for folder in sorted((src/'pilot-responses').glob('batch-*')):
            ss=json.loads((folder/'requests.json').read_text())['samples']; assert not requested.intersection(ss)
            np.testing.assert_equal(official(folder,ss,pilot),q['fitness'][[pos[i] for i in ss]]);requested.update(ss)
        assert requested==set(pos)
        historic_y=u['y'];median=np.nanmedian(historic_y,axis=0);raw=y[matrices['project']]
        np.testing.assert_equal(y[matrices['median']], np.broadcast_to(median,raw.shape))
        # Reconstruct a representative set of original historical genes independently,
        # skipping held lines based on their leading ID before decoding numbers.
        idx=np.unique(np.linspace(0,len(genes)-1,37,dtype=int));v={p:[] for p in historic}
        meta=root/'source-archives/2026-12-05-broad-organoid-cohort-metadata/depmap_model_metadata.json';pid=json.loads(meta.read_text())['PatientID'];lines=set(json.loads((w/'development_seal.json').read_text())['retained_lines'])
        with (root/'source-archives/organoid-fitness-published/depmap24q4/CRISPRGeneEffect.csv').open('rb') as f:
            axis=next(csv.reader([next(f).decode()]))[1:];lookup={entrez(s):i for i,s in enumerate(axis)};columns=[lookup[g] for g in genes[idx]]
            for raw_line in f:
                sample,_,numbers=raw_line.partition(b',');s=sample.decode().strip('"')
                if s in lines:
                    fields=numbers.split(b',');v[pid[s]].append([float(fields[i]) if fields[i].strip() not in (b'',b'NA') else np.nan for i in columns])
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning);rep=np.array([np.nanmean(np.array(v[p],'f4').astype(float),axis=0) for p in u['patients']],'f4')
        np.testing.assert_equal(rep,historic_y[:,idx]);support=[]
        for lib in sorted(set(libs)):
            choose=libs==lib; ss=u['cids'][choose]; pp=recipient==lib
            obs=official(src/('permitted-controls-'+lib),ss,np.r_[pilot,genes]);np.testing.assert_equal(obs,u['cvalues'][choose]);diff=obs[:,k:]-orig[choose,k:];count=np.isfinite(diff).mean(0);support.append(count)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore',RuntimeWarning);shift=np.where(count>=.5,np.nanmedian(diff,axis=0),0).astype('f4');local=np.nanmedian(obs[:,k:],axis=0)
            expected=raw[pp]+shift
            np.testing.assert_equal(expected,y[matrices['project__output_shift'],pp])
            good=np.isfinite(local);np.testing.assert_equal(y[matrices['local_median'],pp][:,good],np.broadcast_to(local[good],(pp.sum(),good.sum())))
            fixed=y[matrices['project__both_shifts'],pp];loc=y[matrices['local_median'],pp];np.testing.assert_equal((fixed+loc)*.5,y[matrices['project__half_local'],pp]);track[lib]=dict(controls=len(ss),receiving=int(pp.sum()),genes_with_control_median=int(good.sum()),nonlandmark_reference_measurements=int(np.isfinite(obs[:,k:]).sum()))
        minimum=np.min(support,axis=0);original=bank['registered_panel'];h=np.isfinite(historic_y).mean(0);np.testing.assert_equal(bank['eligible'],original&(h>=.95)&(minimum>=.5));np.testing.assert_equal(bank['eligible_local90'],original&(h>=.95)&(minimum>=.90))
        if archive_hash(w/'paired_forecasts.npz')!=receipt['forecast_sha256']:raise ValueError('Forecast hash changed')
        report=dict(historical_donors=len(historic),historical_37_gene_replay_exact=int(rep.size),held_patients=len(held),held_screens=len(recipient),control_donors=len(controls),libraries=track,official_pilots_exact=True,all_genes=int(len(genes)),eligible=int(bank['eligible'].sum()),eligible_local90=int(bank['eligible_local90'].sum()),fixed_output_shift_median_and_half_local_exact=True,forecast_sha256=receipt['forecast_sha256'])
    (w/'independent_model_input_audit.json').write_text(json.dumps(report,indent=2)+'\n');print(report,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',type=Path);audit(parser.parse_args().root)
