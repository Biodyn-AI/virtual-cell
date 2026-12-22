"""Verify the Lang total nuclear p27 observable and the six registered SKP2 fluxes."""
import csv
import io
import json
from pathlib import Path
import subprocess
import sys
import time
from xml.etree import ElementTree as ET
import zipfile

import numpy as np


def disable_fast_p27_clearance(source):
    network=ET.fromstring(source)
    affected=[]
    for reaction in network.findall('.//{*}reaction'):
        terms=[n.text.strip() for n in reaction.findall('.//{*}ci')]
        if 'kDeCDKN1B_2' in terms:
            reactants=[n.get('species') for n in reaction.findall('./{*}listOfReactants/{*}speciesReference')]
            if not any(k.endswith('__SKP2') for k in reactants) or not any('CDKN1B_' in k and 'Thr187p_' in k for k in reactants):
                raise ValueError('This is not a phosphorylated p27/SKP2 removal')
            affected.append(reaction.get('id'))
    if affected!=['R528','R623','R624','R625','R662','R663']:
        raise ValueError('Unexpected prospective degradation fluxes')
    param=[p for p in network.findall('.//{*}parameter') if p.get('id')=='kDeCDKN1B_2']
    if len(param)!=1 or float(param[0].get('value'))<=0:raise ValueError('Missing genuine p27 rate')
    param[0].set('value','0')
    return ET.tostring(network),affected


def integrate_native(xml,observables,parameters,network_reader):
    from scipy.integrate import solve_ivp
    names,initial,rules,(rhs,jac)=network_reader(xml)
    grid=60.*np.arange(96*60+1)
    sol=solve_ivp(rhs,(0.,grid[-1]),initial,method='LSODA',t_eval=grid,jac=jac,rtol=1e-8,atol=.001)
    if not sol.success or sol.y.shape!=(124,len(grid)) or not np.isfinite(sol.y).all():raise ValueError(sol.message)
    pts={k:v for k,v in zip(names,sol.y,strict=True)};params={n['parameterId']:float(n['nominalValue']) for n in parameters}
    curves={'tCCNB':sol.y[rules['tCCNB']].sum(axis=0)}
    for short,oid in (('prb','obs_pRB__nuc_median'),('p27','obs_p27__nuc_median')):
        formula=next(o['observableFormula'] for o in observables if o['observableId']==oid)
        zero,remainder=formula.split(' + ',1);gain,terms=remainder.split(' * ',1)
        keys=[t.strip() for t in terms.strip('() ').split('+')]
        if short=='p27' and (len(keys)!=6 or any(not k.startswith('_Nuc__') or 'CDKN1B_' not in k for k in keys)):
            raise ValueError('Different original observable')
        curves[short]=params[zero]+params[gain]*sum(pts[k] for k in keys)
    return curves


def issue(folder,adapter):
    from repeat_p21_barr_issue import remote
    from repeat_p21_lang_projection import cycle_markers
    from repeat_turnover_external_data import digest
    from repeat_turnover_sparse_source import save_json,save_npz

    src=folder.parent/'sources_followup/barr_model/optical_sources/lang_external'
    manifest=json.loads((src/'source_receipt.json').read_text())
    parent=folder.parent/'p21_external_lang';check=json.loads((parent/'native_verified.json').read_text())
    if digest(parent/'native.npz')!=check['native']:raise ValueError('Missing historical original')
    stream=io.BytesIO()
    with zipfile.ZipFile(stream,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for name,meta in manifest.items():
            if digest(src/name)!=meta['sha256']:raise ValueError('Changed original source at '+name)
            z.writestr(name,(src/name).read_bytes())
    # The worker transmits only model curves, with no receiving-well measurements.
    worker=Path(__file__).with_name('repeat_p21_lang_replay.py')
    ours=Path(__file__).read_text().split('def issue(')[0]
    program=worker.read_text()+'\n'+ours+"""
from scipy.integrate import solve_ivp
with zipfile.ZipFile(io.BytesIO(sys.stdin.buffer.read())) as archive:
    xml=archive.read('competitive_cycle_lang.sbml')
    obs=table_bytes(archive.read('competitive_cycle_lang_observables.tsv'))
    params=table_bytes(archive.read('competitive_cycle_lang_parameters.tsv'))
changed,fluxes=disable_fast_p27_clearance(xml)
curves={}
for kind,raw in [('intact',xml),('disabled',changed)]:
    curves.update({kind+'_'+name:value for name,value in integrate_native(raw,obs,params,read_network).items()})
buffer=io.BytesIO();np.savez_compressed(buffer,**curves,fluxes=fluxes);sys.stdout.buffer.write(buffer.getvalue())
"""
    for attempt in range(4):
        try:
            output=remote(adapter,program,stream.getvalue());break
        except subprocess.CalledProcessError as e:
            if e.returncode!=255 or attempt==3:raise
            time.sleep(20)
    with np.load(io.BytesIO(output)) as raw:
        curves={k:raw[k] for k in raw.files if k!='fluxes'};fluxes=raw['fluxes'].tolist()
    with np.load(parent/'native.npz') as prev:
        begin,end=cycle_markers(prev['tCCNB'])
        compared={}
        for short,key in [('p27','obs_p27__nuc_median'),('prb','obs_pRB__nuc_median'),('tCCNB','tCCNB')]:
            v=prev[key];new=curves['intact_'+short];np.testing.assert_allclose(new,v,rtol=1e-6,atol=1e-7)
            compared[short]=float(np.max(abs(v-new)))
    prof={k:v[begin:end] for k,v in curves.items() if not k.endswith('tCCNB')}
    with (src/'competitive_cycle_lang_measurements.tsv').open() as fp:records=list(csv.DictReader(fp,delimiter='\t'))
    for tag in ('prb','p27'):
        name='obs_pRB__nuc_median' if tag=='prb' else 'obs_p27__nuc_median'
        obs=[r for r in records if r['observableId']==name]
        clock=[float(r['time']) for r in obs]
        if len(clock)!=600 or clock[0]!=0 or clock[300]!=68400 or np.any(np.diff(clock)<=0):raise ValueError(name)
        prof['empirical_'+tag]=np.array([float(r['measurement']) for r in obs[:300]])
    output=folder/'native.npz';save_npz(output,curves);dest=folder/'profiles.npz';save_npz(dest,prof)
    save_json(folder/'kinetic_verification.json',dict(original=manifest,registered_fluxes=fluxes,original_fit=check['actual']['source_fit']['obs_p27__nuc_median'],
              reference=digest(parent/'native.npz'),original_curve_max_error=compared,native=digest(output),profiles=digest(dest),
              phase_start=int(begin),phase_end=int(end),registered_model=digest(worker),runner=digest(Path(__file__)),
              intact_p27_range=np.ptp(prof['intact_p27']).item(),disabled_p27_range=np.ptp(prof['disabled_p27']).item(),
              registration=digest(folder/'registration.md'),execution='ihor1 250 MiB'))


if __name__=='__main__':issue(Path(sys.argv[1]),Path(sys.argv[2]))
