"""Replay adherent-organoid predictions without opening measured gene-fitness outcomes."""
import argparse
import json
from pathlib import Path
import numpy as np

from organoid_trplet import digest
from organoid_trplet_score import axis_map
from predict_organoid_adherent import STUDY,WEIGHTS,anchored,apply,parts


def verify(benchmark,installation,output):
    folder=benchmark/'analyses'/STUDY
    hashes=json.loads((folder/'global_seal.json').read_text())['files']
    for name in ['query.npz','project_forecasts.npz','isozyme_forecasts.npz']:
        if digest(folder/name)!=hashes[name]:raise ValueError('Changed frozen archive '+name)
    with np.load(folder/'project_forecasts.npz') as b:
        genes=b['genes'];ids=b['ids'];m=list(b['methods']);v=b['forecasts']
        keys=['0','0.25','0.5','0.75','1']
        reference={w:v[m.index('conventional_plus_'+key)] for w,key in zip(WEIGHTS,keys)}
        winner=v[m.index('anchored_433')]
    with np.load(folder/'isozyme_forecasts.npz') as b:
        np.testing.assert_array_equal(b['ids'],ids)
        ci=axis_map(genes,b['genes'])
        coupled=b['forecasts'][list(b['methods']).index('own_RNA_and_Human2')]
    with np.load(folder/'query.npz') as b:
        np.testing.assert_array_equal(b['ids'],ids)
        rna=b['genes'];tpm=b['tpm'];labels=b['tissues']
    native=installation/'analyses'/STUDY
    with np.load(native/'portable_parameters.npz') as b:
        allowed=b['allow_missing']
    output_receipt={};order=np.random.default_rng(413173).permutation(len(rna))
    selection=[('shuffled_full_batch',np.arange(len(ids)),order),('measured_only',np.arange(len(ids)),order[~allowed[order]])]
    selection.extend((str(key),np.array([i]),order) for i,key in enumerate(ids))
    for label,rows,cols in selection:
        incoming=dict(genes=rna[cols],tpm=tpm[np.ix_(rows,cols)],tissues=labels[rows])
        prepared=parts(installation,incoming,True)
        np.testing.assert_array_equal(prepared[0],genes)
        np.testing.assert_array_equal(prepared[4],ci)
        if label=='measured_only' and set(prepared[-1])!=set(rna[allowed]):raise ValueError('Missing-gene policy differs')
        base=(*prepared[:5],None,prepared[-1])
        errors={'anchored_433':float(abs(anchored(installation,prepared)[1]-winner[rows]).max())}
        for w in WEIGHTS:
            y=apply(base,w)[1];errors[str(w)]=float(abs(y-reference[w][rows]).max())
        y=apply(prepared,.5)[1]
        errors['human2']=float(abs(y[:,ci]-coupled[rows]).max())
        untouched=np.ones(len(genes),bool);untouched[ci]=False
        np.testing.assert_array_equal(y[:,untouched],apply(base,.5)[1][:,untouched])
        output_receipt[label]=errors
    result=dict(samples=len(ids),genes=len(genes),human2_genes=len(ci),max_abs_error=max(max(e.values()) for e in output_receipt.values()),
                numerical_replay=output_receipt,source_forecast_hashes=hashes,
                portable_parameter_sha256=digest(native/'portable_parameters.npz'))
    output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    if result['max_abs_error']>2e-6:raise ValueError('Frozen predictions differ; see '+str(output))


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    for n in ('benchmark','installation','output'):a.add_argument(n,type=Path)
    opt=a.parse_args();verify(opt.benchmark,opt.installation,opt.output)
