"""Reproduce independent published cell-cycle trajectories with their original parameters."""
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import time
import zipfile

import numpy as np


def last_profile(clock, crossings, p27, rb):
    if len(crossings)<4:
        raise ValueError('Too few genuine cycle landmarks')
    a,b,c=crossings[-3:]
    periods=np.diff(clock[[a,b,c]])
    if np.min(periods)<=0 or abs(periods[0]/periods[1]-1)>.05:
        raise ValueError('Final two cycle periods differ')
    u=np.arange(256)/256
    curves=[np.interp(u,np.arange(j-i)/(j-i),p27[i:j]) for i,j in [(a,b),(b,c)]]
    span=float(np.ptp(p27[b:c]))
    error=float(np.sqrt(np.mean((curves[0]-curves[1])**2))/span) if span else float('inf')
    if not np.isfinite(error) or error>.10:
        raise ValueError('Final inhibitor cycles differ')
    return dict(p27=p27[b:c],**{k:v[b:c] for k,v in rb.items()},period=float(periods[1]),last_curve_relative_rmse=error)


def gerard_proxies(states):
    inhibitor=sum(states[k] for k in ('Mdp27','Mep27','Map27','Mbp27','p27','p27p'))
    rb=dict(double=states['pRBpp'],all=states['pRBpp']+states['pRBp']+states['pRBc2'])
    cyclin=sum(states[k] for k in ('Cb','Mb','Mbi','Mbp27'))
    return inhibitor,rb,cyclin


def gerard(mod):
    from scipy.integrate import solve_ivp
    from scipy.signal import find_peaks
    labels=mod['createLegends']()[0];initial,parameters=mod['initConsts']()
    if len(initial)!=66 or len(set(labels))!=66:raise ValueError('Different deposited Gérard model')
    dt=.05;clock=np.arange(0.,260.+dt/2,dt)
    answer=solve_ivp(lambda t,y:mod['computeRates'](t,y,parameters),(clock[0],clock[-1]),initial,t_eval=clock,
                     method='LSODA',rtol=1e-8,atol=1e-10)
    if not answer.success or not np.isfinite(answer.y).all():raise ValueError(answer.message)
    named={k.split(' in component ')[0]:row for k,row in zip(labels,answer.y)}
    p27,rb,cyclin=gerard_proxies(named)
    peaks=find_peaks(cyclin,distance=int(4/dt),prominence=np.ptp(cyclin[400:])*.1)[0]
    crosses=[]
    for left,right in zip(peaks,peaks[1:]):
        low=left+int(np.argmin(cyclin[left:right]))
        if low>left:
            crosses.append(left+np.flatnonzero(cyclin[left:low+1]<=(cyclin[left]+cyclin[low])/2)[0])
    return dict(clock=clock,p27=p27,cyclin=cyclin,crossings=np.asarray(crosses),**rb)


def conradie(copasi,sbml):
    data=copasi.CRootContainer.addDatamodel()
    if not data.importSBMLFromString(sbml.decode()):raise ValueError(copasi.CCopasiMessage.getAllMessageText())
    task=data.getTask('Time-Course');task.setScheduled(True)
    prob=task.getProblem();prob.setDuration(140.);prob.setStepNumber(7000);prob.setTimeSeriesRequested(True)
    if not task.process(True):raise ValueError(copasi.CCopasiMessage.getAllMessageText())
    ts=task.getTimeSeries();n=ts.getRecordedSteps()
    if n!=7001:raise ValueError(('Missing original model times',n))
    clock=np.array([ts.getData(i,0) for i in range(n)])
    index={ts.getSBMLId(j,data):j for j in range(1,ts.getNumVariables())}
    def observed(k):
        j=index[k];return np.asarray([ts.getConcentrationData(i,j) for i in range(n)])
    vals={k:observed(k) for k in ('P27','CA','CD','CE','var1','var4','var5','var6','CYCB','MASS')}
    p27=sum(vals[k] for k in ('P27','CA','CD','CE'))
    complement=sum(vals[k] for k in ('var4','var5','var6'))
    mass=vals['MASS'];division=1+np.flatnonzero(mass[1:]<.8*mass[:-1])
    return dict(clock=clock,p27=p27,designated=vals['var1'],complement=complement,
                cyclin=vals['CYCB'],mass=mass,crossings=division)


def check_curated_figure(image,clock,cyclin):
    from PIL import Image
    rgb=np.array(Image.open(image).convert('RGB'))
    if rgb.shape!=(442,598,3):raise ValueError('Changed BioModels curation graph')
    obs=[];est=[]
    # Restrict to the unobstructed section of the original cyclin-B magenta curve.
    for x in range(99,395):
        col=rgb[39:367,x]
        pix=np.flatnonzero((col[:,0]>195)&(col[:,1]<95)&(col[:,2]>175))+39
        if not (1<=len(pix)<=5):continue
        obs.append((367.-np.median(pix))*4/330.)
        est.append(np.interp((x-96.)*28/463.,clock,cyclin))
    dif=np.abs(np.array(est)-obs)
    if len(dif)<240 or np.median(dif)>.10 or np.sqrt(np.mean(dif**2))>.16:
        raise ValueError(('Published Figure 2 numerical reproduction failed',len(dif),np.median(dif),np.sqrt(np.mean(dif**2))))
    return dict(pixels=len(dif),median_absolute_error=float(np.median(dif)),rmse=float(np.sqrt(np.mean(dif**2))),plot_y_range=[0,4])


def run(folder,model,adapter):
    from repeat_p21_barr_issue import remote
    from repeat_turnover_external_data import digest
    from repeat_turnover_sparse_source import save_json,save_npz
    source=folder.parent/'sources_followup/barr_model/optical_sources/p27_independent_dynamical_models'
    script=Path(__file__).read_text().split('def run(')[0]
    if model=='gerard':
        original=source/'gerard_generated.py'
        original_sha=json.loads((source/'source_receipt.json').read_text())['gerard'][original.name]['sha256']
        if digest(original)!=original_sha:raise ValueError('Changed deposited native model')
        packet=original.read_bytes()
        action="mod={'__name__':'published_original'};exec(compile(sys.stdin.buffer.read(),'gerard_generated.py','exec'),mod);out=gerard(mod)"
    else:
        original=source/'BIOMD0000000265_url.xml'
        expected=json.loads((source/'conradie_files.json').read_text())['main'][0]['sha256sum']
        if digest(original)!=expected:raise ValueError('Different curated SBML')
        import COPASI
        from xml.etree import ElementTree as ET
        wheel=next(source.glob('*macosx*arm64.whl'))
        if digest(wheel)!='0c9fa2452342931a6a87b0d844132271f33140267de83e3a77128002d6e0590b':
            raise ValueError('Different original COPASI wheel')
        with zipfile.ZipFile(wheel) as z:
            for n in z.namelist():
                if n.startswith('COPASI/') and not n.endswith('/'):
                    if hashlib.sha256(z.read(n)).hexdigest()!=digest(source/'native_mac_copasi'/n):
                        raise ValueError('Changed native COPASI runtime')
        xml=original.read_bytes()
        events=[e.get('id') for e in ET.fromstring(xml).findall('.//{*}event')]
        if events!=['r31Ifpart1','r31Ifpart2','divisionEvent','checkEvent']:
            raise ValueError('Unexpected published events')
        values=conradie(COPASI,xml)
    if model=='gerard':
        code=script+'\n'+action+"\nbuf=io.BytesIO();np.savez_compressed(buf,**out);sys.stdout.buffer.write(buf.getvalue())"
        for attempt in range(5):
            try:
                raw=remote(adapter,code,packet);break
            except subprocess.CalledProcessError as e:
                if e.returncode!=255 or attempt==4:raise
                time.sleep(20)
        with np.load(io.BytesIO(raw)) as r:values=dict(r)
    native=folder/(model+'_native.npz');save_npz(native,values)
    maps=('double','all') if model=='gerard' else ('designated','complement')
    final=last_profile(values['clock'],values['crossings'],values['p27'],{k:values[k] for k in maps})
    checks={k:final.pop(k) for k in ('period','last_curve_relative_rmse')}
    if model=='conradie':
        checks['curator_figure2']=check_curated_figure(source/'curation_image.png',values['clock'],values['cyclin'])
        checks['wheel']=digest(wheel);checks['original_events']=events
        cuts=values['crossings'];mass=values['mass']
        ratio=mass[cuts]/mass[cuts-1]
        if np.max(abs(ratio-.5))>.002:raise ValueError('Division events did not halve mass')
        checks['division_mass_ratios']=ratio.tolist()
    output=folder/(model+'_profile.npz');save_npz(output,final)
    save_json(folder/(model+'_verified.json'),dict(model=digest(original),native=digest(native),profile=digest(output),
              plan=digest(folder/'registration.md'),landmarks=len(values['crossings']),checks=checks,host=('ihor1' if model=='gerard' else 'bounded Mac CPU'),runner=digest(Path(__file__))))


if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]))
