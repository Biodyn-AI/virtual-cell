"""Run the authored FDA O'Hara–Rudy equations on matched concentrations and pulse intervals."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import ctypes
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import subprocess
import sys
import zipfile

import numpy as np
import pandas as pd
from scipy.integrate import odeint

from human_coupling_v3 import channel_blocks, digest, native_apd

KINETICS=('Kmax','Ku','n','halfmax','Vhalf')


def build(source,library):
    # Replace only R's C wrapper header requirement. The entire native derivative and
    # initialisation functions are copied verbatim into the compiled translation unit.
    raw=Path(source).read_text();start=raw.index('#include <R.h>');end=raw.index('#include <time.h>');
    code=raw[:start]+'#include <math.h>\n#include <stdlib.h>\n#define error(s) abort()\n'+raw[end:]
    code+='\nvoid load_parameters(const double *p){for(int i=0;i<59;i++)parms[i]=p[i];}\n'
    cc=['cc','-x','c','-std=c99','-O2','-fPIC','-shared','-','-o',str(library),'-lm']
    if sys.platform=='darwin':
        cc[1:1]=['-isysroot','/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk','-B/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin']
    subprocess.run(cc,input=code.encode(),check=True)


def constants(default,blocks,kinetic):
    p=default.copy();p.update(GKrfc=1.1,T=37.,Kmax=0.,Kt=0.)
    scaling={'GKrfc':1.114,'GNaLfc':2.661,'GKsfc':1.870,'GK1fc':1.698,'PCafc':1.007}
    for key,scale in scaling.items():p[key]/=scale
    for i,name in enumerate(('GKrfc','PCafc','GNaLfc','GNafc','GKsfc','GK1fc','Gtofc')):
        if i!=0 or kinetic is None:p[name]/=1-blocks[i]
    if kinetic is not None:p.update(kinetic,Kt=3.5e-5)
    return p


def draw(archive,drug):
    with zipfile.ZipFile(archive) as z:
        frame=pd.read_csv(io.BytesIO(z.read(drug+'_boot_pars.csv')))[list(KINETICS)]
    r=frame.rank(pct=True).to_numpy();index=int(np.argmin(((r-.5)**2).sum(1)))
    return frame.iloc[index].to_dict(),index


def run_job(args):
    lib,default,initial,drug,dose,um,blocks,kinetic,mode,beats=args
    library=ctypes.CDLL(str(lib.resolve()));library.load_parameters.argtypes=[ctypes.c_void_p];library.load_parameters.restype=None
    p=np.asarray(list(constants(default,blocks,kinetic).values()),float);library.load_parameters(p.ctypes.data)
    neq=ctypes.c_int(50);argsizes=(ctypes.c_int*1)(8);out=np.empty(8);dy=np.empty(50);targ=ctypes.c_double(0.)
    fn=library.derivs;fn.argtypes=[ctypes.c_void_p]*6;fn.restype=None
    x=np.append(initial,0.);x[48]=1000*um if kinetic is not None else 0.
    result={}
    for beat in range(1,beats+1):
        traces=[]
        for left,right in ((0.,.5),(.5,1000.)):
            low,right_edge=np.nextafter(left,right),np.nextafter(right,left)
            def rhs(y,t):
                targ.value=min(max(t,low),right_edge)
                fn(ctypes.byref(neq),ctypes.byref(targ),y.ctypes.data,dy.ctypes.data,out.ctypes.data,argsizes)
                return dy.copy()
            t=np.arange(left,right,.5) if beat in (3,30) else np.array([left])
            t=np.append(t,right)
            y,info=odeint(rhs,x,t,rtol=2e-6,atol=2e-9,hmax=3.,mxstep=30000,tcrit=[right],full_output=True)
            if not np.isfinite(y).all() or info['message']!='Integration successful.':raise RuntimeError((drug,dose,mode,beat,info['message']))
            if beat in (3,30):traces.append((t[:-1],y[:-1,0]))
            x=y[-1].copy()
        if beat in (3,30):
            times=np.concatenate([t for t,v in traces]+[[1000.]])
            v=np.concatenate([v for t,v in traces]+[[x[0]]]);peak=v.max()
            result[str(beat)]=native_apd(times,v) if peak>-20 and peak-v[0]>=40 and v[-1]<v[0]+.1*(peak-v[0]) else None
    return dict(drug=drug,dose=dose,mode=mode,apd=result)


def freeze(source,library,out,workers):
    if out.exists():raise ValueError('Frozen comparator exists')
    default={k:float(v) for k,v in (line.split() for line in (source/'fda_pars.txt').read_text().splitlines())}
    initial=np.loadtxt(source/'fda_states.txt',usecols=[1]);assert len(default)==59 and len(initial)==49
    hill={row['drug']:row for row in csv.DictReader((source/'newCiPA.csv').open())};design=json.loads((source/'design_um.json').read_text());draws={};jobs=[]
    for drug,concs in sorted(design.items()):
        kinetic,index=draw(source/'fda_herg_results.zip',drug);draws[drug]=index
        for dose,um in enumerate(concs,1):
            blocks=channel_blocks(hill[drug],um)
            for k,mode,beats in ((None,'matched_static',3),(kinetic,'dynamic',30)):
                jobs.append((library,default,initial,drug,dose,um,blocks,k,mode,beats))
    vehicle=run_job((library,default,initial,'vehicle',0,0.,np.zeros(7),None,'vehicle',30))
    with ProcessPoolExecutor(max_workers=workers) as pool:rows=list(pool.map(run_job,jobs))
    archive={'frozen_utc':datetime.now(timezone.utc).isoformat(),'author_source_sha256':digest(source/'fda_newordherg_qNet.c'),'script_sha256':digest(__file__),
             'source_sha256':{k:digest(source/k) for k in ('fda_states.txt','fda_pars.txt','fda_herg_results.zip','design_um.json','newCiPA.csv')},
             'kinetic_draw_index':draws,'vehicle':vehicle,'rows':rows}
    out.write_text(json.dumps(archive,indent=2,allow_nan=False)+'\n');print('FDA forecasts',len(rows),'vehicle',vehicle,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['compile','freeze']);p.add_argument('source',type=Path);p.add_argument('library',type=Path);p.add_argument('--out',type=Path);p.add_argument('--workers',type=int,default=3);a=p.parse_args()
    if a.stage=='compile':build(a.source/'fda_newordherg_qNet.c',a.library)
    else:freeze(a.source,a.library,a.out,a.workers)
