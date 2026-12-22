"""Verify the author's unmodified SILAC intensity function and report the matched technical readout."""
import ast
from hashlib import sha256
import inspect
import json
from pathlib import Path
import sys
import tarfile

import numpy as np
from repeat_p21_probability109_issue import checked,stream_packet
from repeat_p21_probability_review import remote
from repeat_turnover_16h_atlas115_measure import integrate_pairs,riana_pairs
from repeat_turnover_16h_atlas115_receivers import verify_issue
from repeat_turnover_16h_atlas115_scores import metrics_program
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json


def reference_case(fn,proton):
    from types import SimpleNamespace
    import pandas as pd
    tests={}
    for end,charge,z,light in [('K',2,8,500.),('R',3,10,530.),('K',4,8,370.)]:
        heavy=light+z*1.001/charge;mz=np.sort(np.array([light*(1-18e-6),light,light*(1+6e-6),heavy,heavy*(1+8e-6),heavy*(1+19e-6)]))
        records=np.arange(1,7);minutes=np.array([.50,.65,.76,.80,.85,1.3])
        spectra=[np.c_[mz,np.arange(1,7,dtype=float)*k] for k in records]
        sample=SimpleNamespace(scan_idx=np.array([1,4,7,10,13,16]),rt_idx=minutes,msdata=spectra)
        table=pd.DataFrame({'peptide mass':[(light-proton)*charge]*2,'charge':[charge]*2,'concat':['p','p'],'pep_id':['p','p'],'scan':[5,12]})
        source=fn(0,table,[0,z],rt_tolerance=10/60,mass_tolerance=25e-6,mzml=sample,use_range=True,mass_defect='SILAC')
        # All six timestamps are deliberately away from the interval boundaries.
        lo,hi=(minutes[1]-10/60)*60,(minutes[3]+10/60)*60
        integrator=np.trapezoid if hasattr(np,'trapezoid') else np.trapz
        expected=np.array([integrator(source[col],x=source['rt']*60) for col in ('m0','m'+str(z))])
        key=('GENE','PEP'+end,charge,light,heavy)
        areas,seen=integrate_pairs(np.array([lo]),np.array([hi]),riana_pairs([key]),
                  [(t*60,s[:,0],s[:,1]) for t,s in zip(minutes,spectra)],12.5)
        np.testing.assert_allclose(areas[0],expected,atol=1e-10,rtol=0);assert seen[0]==len(source)
        tests[end+'/'+str(charge)]=dict(scans=int(seen[0]),absolute_error=float(np.max(abs(expected-areas[0]))),
            original_area=expected.tolist(),old_fraction=float(expected[0]/expected.sum()))
    return tests


def qualify(studies,repo):
    root=studies/'2026-12-08-repeat-protein-16h-transfer';area=root/'riana_qualification'
    rec=json.loads((area/'pypi_registration.json').read_text())['urls'][0];archive=checked(area/rec['filename'],rec['digests']['sha256'])
    with tarfile.open(archive) as t:
        prefix='riana-0.7.1/riana/'
        impl=t.extractfile(prefix+'integrate.py').read().decode();constants=t.extractfile(prefix+'constants.py').read().decode()
    node=next(a for a in ast.parse(impl).body if isinstance(a,ast.FunctionDef) and a.name=='get_isotopomer_intensity')
    function=ast.get_source_segment(impl,node)
    # Isolate the exact released function so the remote host does not need the
    # author's unrelated Percolator parser or a disk-resident mzML collection.
    program='import json,sys,numpy as np,pandas as pd\nfrom types import SimpleNamespace\n'
    values={st.targets[0].id:ast.literal_eval(st.value) for st in ast.parse(constants).body if isinstance(st,ast.Assign) and isinstance(st.targets[0],ast.Name)
            and st.targets[0].id in ('SILAC_MASSDIFF','PROTON_MASS')}
    program+='constants=SimpleNamespace(**'+repr(values)+')\n'+function+'\n'
    program+='\n'.join(inspect.getsource(f) for f in (integrate_pairs,riana_pairs,reference_case))
    program+="\nprint(json.dumps(reference_case(get_isotopomer_intensity,constants.PROTON_MASS)))\n"
    adapter=studies/'2026-12-07-repeat-tabdpt-gpu/post_reboot/transport/remote_capacity.py'
    evidence=json.loads(remote(adapter,program,'qualify_original',b''))
    save_json(area/'verified.json',dict(version='0.7.1',package=digest(archive),published_function_sha256=sha256(function.encode()).hexdigest(),
        constants=values,tests=evidence,registration=digest(repo/'docs/repeat_turnover_16h_riana_qualification.md'),receiver_values_accessed=0))


def review(studies,backup,repo):
    root,issue=verify_issue(studies,backup);area=root/'riana_qualification'
    proof=json.loads((area/'verified.json').read_text())
    with np.load(root/'primary.npz') as pri:ids=pri['ids'];p=pri['values'];names=pri['names']
    original=json.loads((root/'results.json').read_text())['panels']['primary/colorado/native']
    path=root/'outcomes/colorado.npz';receipt=json.loads(path.with_suffix('.json').read_text());checked(path,receipt['outcome'])
    with np.load(path) as b:
        index={v:i for i,v in enumerate(b['ids'])};rows=[index[q] for q in ids];main=b['old_fraction'][rows];alt=b['riana_old_fraction'][rows];cultures=b['cultures'].tolist()
    adapter=studies/'2026-12-07-repeat-tabdpt-gpu/post_reboot/transport/remote_capacity.py';impl=metrics_program()
    overall=json.loads(remote(adapter,impl,'sensitivity',stream_packet(y=alt,pred=p,names=names,draws=4096)))
    matched=np.isfinite(main).any(1)&np.isfinite(alt).any(1);paired={}
    for k,m in [('primary',main),('software',alt)]:
        paired[k]=json.loads(remote(adapter,impl,'matched_measurement',stream_packet(y=m[matched],pred=p[matched],names=names,draws=4096)))
    from scipy.stats import spearmanr
    coverage={}
    for j,c in enumerate(cultures):
        a,b=main[:,j],alt[:,j];common=np.isfinite(a+b);delta=b[common]-a[common]
        rho=float(spearmanr(a[common],b[common]).statistic) if common.sum()>1 else None
        coverage[c]=dict(main=int(np.isfinite(a).sum()),software=int(np.isfinite(b).sum()),paired=int(common.sum()),
            rank=rho if rho is not None and np.isfinite(rho) else None,median_difference=float(np.median(delta)) if len(delta) else None,
            mean_absolute_difference=float(np.mean(abs(delta))) if len(delta) else None)
    dest=area/'results.json'
    save_json(dest,dict(technical=True,source_digest=proof['package'],physical=digest(path),issue=issue['release'],
        original_coverage=original['observed'],original_gain=original.get('gain'),software=overall,matched=paired,preparations=coverage))
    save_json(repo/'results/repeat_turnover_16h_riana_summary.json',dict(technical=True,full=digest(dest),coverage=coverage,
        original_coverage=original['observed'],software_coverage=overall['observed'],main_gain=original.get('gain'),software_gain=overall.get('gain')))


if __name__=='__main__':
    if sys.argv[1]=='qualify':qualify(*(Path(v).resolve() for v in sys.argv[2:4]))
    else:review(*(Path(v).resolve() for v in sys.argv[2:5]))
