"""Audit 633 endpoints before testing their matched statistical shape and scale controls."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts import systems_waves_score as earlier
from vhcell.systems_refractory import NAMES, components, paired

PLAN = '17a2f4067a586b12371f79568d667ea0646a26c9a1ed5b57a0f548abb6f57a49'
PINS = {
    "Kiselev": "4bd00502f41bc66839b691bb81273b909de6aff9f8c62874a3349323463bb713",
    "Manchester": "a156c016db7f544089ee27879af06b666a97dc038a60fecdc6f0d619eec2a9bc",
    "Weizmann": "e29d187c927c60b3aeb0c2220ece389b304a3e28a2ff670160c29f7684f59f2d"
}


def check_endpoints(packet,original):
    if (list(packet['names'])!=NAMES or not np.isfinite(packet['predictions']).all()
            or packet['predictions'].shape!=(6,len(original['genes']),len(original['minutes']))
            or any(not np.array_equal(packet[k],original[k]) for k in ('genes','minutes'))):
        raise ValueError('Altered panel or forecast labels')
    for j,key in enumerate(('pulse_response','pulse_recovery')):
        if not np.array_equal(packet['predictions'][j],original['predictions'][list(original['names']).index(key)]):
            raise ValueError('Endpoint does not exactly reproduce original forecast')


def validated(folders):
    records = earlier.authenticate(folders)
    forecasts = {}
    for lab,pin in PINS.items():
        folder = folders['642']/lab
        src = folder/'issued.json'
        if earlier.digest(src)!=pin:
            raise ValueError('Changed packet receipt')
        meta = json.loads(src.read_bytes())
        ref = records['633',lab]
        for field in ('receiver','held','sources','input','design','upstream','references','count_source',
                      'manchester','manchester_array','auxiliary'):
            if meta[field]!=ref[field]:
                raise ValueError('Different source evidence')
        if (meta['models']!=NAMES or meta['nominee'] is not None
                or any(earlier.digest(earlier.REPO/k)!=v for k,v in meta['code'].items())):
            raise ValueError('Changed implementation')
        for k in ref['held']:
            path = folder/(k+'.npz')
            if earlier.digest(path)!=meta['outputs'][k]:
                raise ValueError('Hash mismatch')
            with np.load(path) as a,np.load(folders['633']/lab/path.name) as b:
                check_endpoints(a,b)
                forecasts[k] = a['predictions']
    return forecasts


def compare(values,width):
    result = {}
    def add(key,gain,denominator):
        relative = 100*gain/denominator
        row = dict(gain=float(gain[0]),gain_pct=float(relative[0]),
                   omissions=gain[1:width+1].tolist())
        for suffix,series in (('',gain),('_pct',relative)):
            q = np.quantile(series[1+width:],[.0125,.025,.975,.9875])
            for endpoint,level,x in zip(['lower','lower','upper','upper'],['97_5','95','95','97_5'],q):
                row[endpoint+suffix+'_'+level] = float(x)
        result[key] = row
    if not np.isfinite(values).all() or np.any(values<=0):
        raise ValueError('Undefined loss')
    rr,ii,ir,ri,ip,rp,zero = values.T
    for name,value in zip(NAMES,values.T[:-1],strict=True):
        add(name+'_v_zero',zero-value,zero)
    add('RR_v_II',ii-rr,ii)
    for metric,a,b in [('rms',ir,ri),('peak',ip,rp)]:
        for label,x in [('IR',a),('RI',b)]:
            add('RR_v_'+label+'_'+metric,x-rr,x)
            add(label+'_'+metric+'_v_II',ii-x,ii)
        effects = components(rr,a,b,ii)
        np.testing.assert_allclose(effects['shape']+effects['amplitude'],ii-rr,rtol=0.,atol=1.e-14)
        for label,x in effects.items():
            add(metric+'_'+label,x,ii)
    return result


def assess(root):
    if earlier.digest(earlier.REPO/'docs/repeat_systems_refractory_plan.md')!=PLAN:
        raise ValueError('Changed assessment')
    out = dict(seed=611,draws=16384,pins=PINS,checks={},panels={})
    for scope in ('original','external'):
        spec = json.loads((root/(scope+'.json')).read_bytes())
        folders = {k:Path(v) for k,v in spec['folders'].items()}
        forecasts = validated(folders)
        trials,labels,design = earlier.assemble(folders,scope,spec['additional'])
        for key,(y,old,chrom) in trials.items():
            k = key if scope=='original' else earlier.EXTERNAL
            p = forecasts[k]
            np.testing.assert_array_equal(p[0],old[labels.index('pulse_response')])
            np.testing.assert_array_equal(p[1],old[labels.index('pulse_recovery')])
            pred = np.concatenate([p,np.zeros_like(p[:1])])
            trials[key] = y,pred,chrom
            out['checks'][key] = earlier.metrics(trials[key],NAMES+['zero'],design[key]['minutes'])
        for name,keys in earlier.groups(scope).items():
            roster = earlier.roster(trials,keys)
            spec = [(j,j,1.) for j in range(7)]
            blocks = [earlier.losses(*trials[k],roster,spec) for k in keys]
            sums,counts = (np.stack(t) for t in zip(*blocks,strict=True))
            values = paired(sums,counts,16384,611)
            rows = compare(values,len(roster))
            out['panels'][name] = dict(series=keys,chromosomes=roster,sums=sums.tolist(),
                counts=counts.tolist(),comparisons=rows,loss=dict(zip(NAMES+['zero'],values[0].tolist())))
            print(name,*[round(rows[k]['gain_pct'],4) for k in
                ('RR_v_II','rms_shape','rms_amplitude','peak_shape','peak_amplitude')],flush=True)
    earlier.write_report(root,out)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    assess(parser.parse_args().folder)
