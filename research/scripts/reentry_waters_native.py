"""Project a donor-calibrated re-entry distribution under the Waters EGF-only protocol."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from rb_phase import exchange
from rb_phase_min_drug import read_gz
from reentry_recruitment import HIGH,LOW,activity_time,gamma_cdf,phase_percentages,stage_samples


def run(folder, source, sealed):
    from fit_erk_rna_response import solve
    from fit_hgf_signal_availability import preparation
    from vhcell.preincubation import add_ligand_bolus
    model=read_gz(sealed)
    cell,_,_,fingerprint=preparation(1.e-9,1)
    minrun=read_gz(folder/"rb_phase_min_frozen.json.gz")
    assert fingerprint==minrun["model_sha256"]
    reference=np.asarray(minrun["curves"]["release"]["pRBpp"])[minrun["hours"].index(48):]
    gain=reference[-1]-reference[0]
    t=np.arange(0,72.25,.25)
    ix=cell.species.index("pRBpp")
    traces={}
    stages=stage_samples(source)[0]["MCF10A"]
    for variant,pre_egf,pre_ins in [("full_prep",12.5,10000/5.808),("EGF_only_prep",10.,0.)]:
        pre=add_ligand_bolus(cell.species,exchange(cell,cell.initial_state),"E",pre_egf*3.12/20)
        pre=add_ligand_bolus(cell.species,pre,"INS",pre_ins)
        fed=solve(cell,pre,[0,1440.],1.e-9).y[:,-1]
        deprived=solve(cell,exchange(cell,fed),[0,2880.],1.e-9).y[:,-1]
        stimulated=add_ligand_bolus(cell.species,exchange(cell,deprived),"E",10*3.12/20)
        rb=solve(cell,stimulated,t*60,1.e-9).y[ix]
        signal=np.maximum(0.,(rb-rb[0])/gain)
        recruit=gamma_cdf(activity_time(t,signal),*model["parameters"]["native_gamma"])
        transit=gamma_cdf(t,*model["parameters"]["native_gamma/transit_gamma"])
        cdf=np.convolve(np.diff(np.r_[0.,recruit]),transit)[:len(t)]*HIGH/100
        pct=phase_percentages(t,cdf,stages)
        traces[variant]={"counts":{k:v[::2].tolist() for k,v in pct.items()},"pRB":(LOW+(HIGH-LOW)*recruit[::2]).tolist(),
                         "rb_nM":rb[::2].tolist(),"first_S_entry":(100*cdf[::2]).tolist()}
    return {"hours":t[::2].tolist(),"projection":traces,"parent_sha256":sha256(sealed.read_bytes()).hexdigest(),"sbml_sha256":fingerprint,
            "source_sha256":sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("results","source","sealed","output"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    a.output.write_bytes(gzip.compress(json.dumps(run(a.results,a.source,a.sealed),sort_keys=True,allow_nan=False).encode(),mtime=0))
