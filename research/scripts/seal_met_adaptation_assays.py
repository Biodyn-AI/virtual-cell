"""Enroll the surface-receptor numerical forecasts before opening either antibody assay."""
from pathlib import Path

from forecast_met_receptor_adaptation import ARMS,FIGURE_DOSES,FIG_HASH,MAT_HASH,PLAN,SOURCE_MAT
from score_flat90_transfer import RESULTS,read_json,require,save,sha

SEAL=RESULTS/'met_adaptation_surface_joint_freeze.json'
HIRES='03a1e6103db8e3ca96b38a4219cbd8e3ba80cdc1d82369b07cdcd50afd836c4f'


def certificate(source):
    sources={'surface-supplement.jpg':FIG_HASH,'surface-publisher-hires.jpg':HIRES,SOURCE_MAT:MAT_HASH}
    require(all(sha(source/k)==h for k,h in sources.items()),'Unexpected receptor source')
    files={}
    for arm in ARMS:
        p=RESULTS/f'met_adaptation_surface_{arm}_forecast.json.gz';d=read_json(p);files[arm]=sha(p)
        require(d['arm']==arm and d['condition_hours']==20 and d['times_min']==[0,150,180] and
                d['source_sha256'][SOURCE_MAT]==MAT_HASH and d['plan_sha256']==sha(PLAN) and
                d['figure_doses']==FIGURE_DOSES and len(d['source_mat_doses'])==19,'Changed receptor forecast design')
        for lig,rows in d['modelled_pools_nmol'].items():
            for pools in rows.values():
                for target in ('EGFR','MET'):
                    surf,total,internal=[pools[target+'_'+q] for q in ('surface','total','internal')]
                    require(all(x>0 and abs((x+y)/t-1)<1e-10 for x,y,t in zip(surf,internal,total)),'Invalid surface quantity')
    return dict(sources_sha256=sources,forecast_sha256=files,plan_sha256=sha(PLAN),
                high_res_plot='Use interior coloured line segments and their endpoints. Check corresponding low-resolution image.',
                ordinate='Scale by the lowest registered background for each receptor and ligand.',
                projection='Source receptor-count weights and native internalization edges')


if __name__=='__main__':
    import argparse
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('source',type=Path)
    save(SEAL,certificate(cli.parse_args().source));print(sha(SEAL))
