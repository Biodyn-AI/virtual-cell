"""Carry earlier nuclear-marker identities forward to the time-stamped held movie frame."""
import argparse
import json
from pathlib import Path
import subprocess
import numpy as np
from scipy import ndimage
from PIL import Image
from repeat_p21_paired_movie_appearance import advance,core
from repeat_p53_native_field import block_mean,segment,match
from repeat_p21_paired_radiation_score import PAIRS,NOMINEE,freeze,summarize
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json,save_npz

REGISTRATION=('registration.md','appearance_registration.md','public_registration.md','earlier.json','projection.json','appearance_projection.json','tracking.npz','appearance_tracking.npz','early_optical.npz','appearance_early.npz')
SOURCE='04a7cac9acfe97c41209631b5c5978d837d18c6c006d34111a9441bb0e0d62a5'


def decode(folder):
    video=folder.parent/'sources_followup/feedforward/sheng_mmc5.mp4'
    if digest(video)!=SOURCE:raise ValueError('Changed original movie')
    dest=folder/'from_issue';dest.mkdir(exist_ok=True)
    base=['ffmpeg','-v','error','-y','-threads','1','-filter_threads','1','-i',str(video),'-map','0:v:0','-vf']
    for filt,extra,name in [("select='between(n,61,78)',crop=1000:744:0:56,format=rgb24,extractplanes=b",['-frames:v','18','-start_number','61'],'marker%03d.png'),("select='eq(n,78)',crop=1000:744:0:56",['-frames:v','1'],'terminal.png'),("select='eq(n,78)',crop=385:52:615:0",['-frames:v','1'],'terminal_clock.png')]:
        subprocess.run(base+[filt,'-fps_mode','passthrough',*extra,str(dest/name)],check=True)
    return dest


def measure(folder):
    issue=json.loads((folder/'issue_restore.json').read_text());manifest=folder/'issue_manifest.json'
    if digest(manifest)!=issue['issue_manifest']:raise ValueError('Unsigned issue')
    for n,value in json.loads(manifest.read_text())['files'].items():
        if digest(folder/n)!=value:raise ValueError(n)
    dest=decode(folder);initial_rgb=np.asarray(Image.open(folder/'earlier_frames/frame060.png').convert('RGB'));prev=ndimage.gaussian_filter(block_mean(initial_rgb[:,:,2]),.7)
    with np.load(folder/'appearance_tracking.npz') as a:pos=a['positions'];vel=a['velocity'];aid=a['all_ids'][a['eligible']];ae=a['eligible']
    with np.load(folder/'tracking.npz') as d:assigned=d['assignment'];last=d['centers'];did=d['all_ids'][d['eligible']];de=d['eligible']
    audit=[]
    for i in range(61,79):
        path=dest/f'marker{i:03d}.png';marker=np.asarray(Image.open(path).convert('L'));next_marker=ndimage.gaussian_filter(block_mean(marker),.7);pos,vel=advance(prev,next_marker,pos,vel);prev=next_marker
        coords,mask=segment(marker);active=np.flatnonzero(assigned>=0);links=match(last,coords);assigned[active]=links[assigned[active]];last=coords
        audit.append([i,digest(path),int(np.isfinite(pos[:,0]).sum()),int((assigned>=0).sum())])
    rgb=np.asarray(Image.open(dest/'terminal.png').convert('RGB'))
    # The independent blue extraction must reconstruct the very same marker used for final association.
    if not np.array_equal(marker,rgb[:,:,2]):raise ValueError('Different terminal blue marker')
    for c,color in enumerate(('red','green')):
        y=core(block_mean(rgb[:,:,c]),pos)[ae]
        regs=ndimage.mean(block_mean(rgb[:,:,c]),mask,np.arange(1,len(last)+1));values=np.full(len(assigned),np.nan);observed=assigned>=0;values[observed]=regs[assigned[observed]]
        for mode,ids,actual in [('appearance',aid,y),('distance',did,values[de])]:
            save_npz(folder/(mode+'_'+color+'_outcomes.npz'),dict(ids=ids,target=actual,observed=np.isfinite(actual)))
    save_json(folder/'tracking_held.json',dict(issue=digest(manifest),movie=digest(folder.parent/'sources_followup/feedforward/sheng_mmc5.mp4'),clock_image=digest(dest/'terminal_clock.png'),terminal=digest(dest/'terminal.png'),markers=audit))


def score(folder):
    if not (folder/'tracking_held.json').exists():raise ValueError('No verified held projection')
    reports={}
    for g,info in json.loads((folder/'earlier.json').read_text()).items():
        with np.load(folder/(g+'_early.npz')) as x,np.load(folder/(g+'_frozen.npz')) as b,np.load(folder/(g+'_outcomes.npz')) as y:
            if not np.array_equal(x['ids'],y['ids']) or not np.array_equal(x['ids'],b['ids']):raise ValueError(g)
            seen=y['observed'];z=x['early'];span=np.ptp(np.percentile(z,[10,90],axis=1),axis=0);w=span[span>0];floor=max(1e-10,.1*np.median(w)) if len(w) else 1.
            if seen.any():
                raw=abs(b['values'][seen]-y['target'][seen,None]);scaled=raw/np.maximum(span[seen,None],floor);v=summarize(scaled,raw,b['names'].tolist(),PAIRS)
            else:v=dict(rank=None,strongest=None,methods={n:None for n in b['names'].tolist()},note='No as-issued cell is still matched at the held frame')
            v.update(issued=len(seen),observed=int(sum(seen)),between_preparation_95=None,output=digest(folder/(g+'_outcomes.npz')));reports[g]=v
    save_json(folder/'held_results.json',dict(nominee=NOMINEE,issue=digest(folder/'issue_manifest.json'),tracking=digest(folder/'tracking_held.json'),groups=reports))


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('stage',choices=['freeze','measure','score']);a.add_argument('folder',type=Path);args=a.parse_args()
    if args.stage=='freeze':freeze(args.folder,REGISTRATION)
    elif args.stage=='measure':measure(args.folder)
    else:score(args.folder)
