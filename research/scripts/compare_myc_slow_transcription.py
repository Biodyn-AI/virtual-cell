"""Compare both 24-hour RNA calibrations against measured MYC RNA and protein."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import statistics

ROOT=Path(__file__).resolve().parents[1]


def timecourse(observed,parent,candidate,times):
    if not (len(times)==len(observed)==len(parent)==len(candidate)) or not times:
        raise ValueError('Incompatible score grids')
    if any(not math.isfinite(x) or x<=0 for x in [*observed,*parent,*candidate]):
        raise ValueError('Positive fold changes required')
    row=dict(times=list(times),observed_fold=list(observed),parent_fold=list(parent),candidate_fold=list(candidate))
    for label,series in [('parent',parent),('candidate',candidate),('no_change',[1.]*len(times))]:
        errors=[math.log2(x/y) for x,y in zip(series,observed)]
        row[label+'_signed_log2_errors']=errors
        row[label+'_mae_log2']=statistics.mean(abs(x) for x in errors)
    return row


def compare():
    def read(stem):
        body=(ROOT/'results'/(stem+'.json')).read_bytes()
        hashes[stem]=sha256(body).hexdigest()
        return json.loads(body)
    hashes={}
    gross=read('myc_late_rna_evaluation')['groups']
    late_parent=read('myc_late_balance_forecast')
    rppa=read('gross_myc_protein_kinetics_score')
    golan=read('golan_lavi_fos_myc_score')['assays']
    amit=read('gse6784_fos_myc_score')
    parent=read('ieg_pulse_myc_only')['cohorts']
    early_studies=[('Zeisel',golan['rna']['MYC'],'zeisel_rna','rna_nM'),
                   ('Amit',amit['genes']['MYC'],'amit_rna','rna_nM'),
                   ('Golan',golan['protein']['MYC'],'golan_protein','protein_copies')]
    models={}
    for tag in ('6','12'):
        candidate=read('myc_slow_'+tag+'h_forecast')
        endpoints={}
        for cohort,observations in gross.items():
            endpoints['Gross_RNA_'+cohort]=timecourse([r['RNA_fold'] for r in observations],
                [r['RNA_fold'] for r in late_parent['matched'][-2:]],candidate['Gross_RNA_fold'][-2:],[24,48])
        proteins=[2**v for v in rppa['observed_log2_egf_over_pbs']]
        old=[r['protein_fold'] for r in late_parent['matched']]
        endpoints['Gross_protein_all_h']=timecourse(proteins,old,candidate['Gross_protein_fold'][1:],late_parent['hours'])
        endpoints['Gross_protein_late_h']=timecourse(proteins[-2:],old[-2:],candidate['Gross_protein_fold'][-2:],[24,48])
        for label,study,cohort,key in early_studies:
            previous=parent[cohort]
            new=candidate['arms'][label]
            if previous['minutes']!=new['minutes'] or previous['minutes'][0]!=0:
                raise ValueError('Prior and candidate sample schedules differ')
            old=previous['readings']['MYC']['own_initial_fold'][1:]
            predicted=[v/new[key][0] for v in new[key][1:]]
            observed=[2**v for v in study['observed_log2_fold'][1:]]
            endpoints[label]=timecourse(observed,old,predicted,new['minutes'][1:])
            if label=='Golan':
                early=sum(t<=480 for t in new['minutes'][1:])
                endpoints['Golan_first_8h']=timecourse(observed[:early],old[:early],predicted[:early],new['minutes'][1:1+early])
        models[tag+'h']=dict(gain=candidate['gain'],sbml_sha256=candidate['sbml_sha256'],scores=endpoints)
    return dict(models=models,input_sha256=hashes)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',required=True,type=Path)
    path=parser.parse_args().out
    report=compare()
    with path.open('x') as f:
        json.dump(report,f,allow_nan=False,separators=(',',':'));f.write('\n')
