"""Review human MYC RNA turnover in acute and late MCF10A EGF assays."""
from math import log2
from pathlib import Path

from compare_myc_slow_transcription import timecourse
from score_flat90_transfer import RESULTS,read_json,require,save,sha


def fold(study,marker,minutes,paired):
    amounts=study['amount_nM']
    values=[]
    for minute in minutes:
        i=study['minutes'].index(minute)
        denominator=amounts['PBS'][marker][i] if paired else amounts['EGF'][marker][0]
        values.append(amounts['EGF'][marker][i]/denominator)
    return values


def study():
    sources={}
    def read(name):
        path=RESULTS/name
        sources[name]=sha(path)
        return read_json(path)
    tracks={}
    precision={}
    for strength in ('native','shrunk','full'):
        runs=[read('human_myc_rna_transfer_'+strength+suffix+'.json.gz') for suffix in ('','_tight')]
        require(runs[0]['sbml_sha256']==runs[1]['sbml_sha256'],'Different MYC model at tighter tolerance')
        tracks[strength]=runs[1]['readouts']
        differences=[]
        for name,cohort in tracks[strength].items():
            for arm,signals in cohort['amount_nM'].items():
                for g,curve in signals.items():
                    other=runs[0]['readouts'][name]['amount_nM'][arm][g]
                    require(len(curve)==len(other)==len(cohort['minutes']),'MYC trajectory has missing clocks')
                    differences.extend(abs(log2(x/y)) for x,y in zip(curve,other))
        precision[strength]=max(differences)
    require(max(precision.values())<1e-4,'MYC RNA turnover replay failed')
    carrera=read('carrera_myc_stock_score.json')['methods']['primary']['guide_balanced']['observed_log2']
    golan=read('golan_lavi_fos_myc_score.json')['assays']
    amit=read('gse6784_fos_myc_score.json')['genes']['MYC']['observed_log2_fold']
    gross=read('myc_late_rna_evaluation.json')['groups']['primary']
    gross_protein=read('gross_myc_protein_kinetics_score.json')['observed_log2_egf_over_pbs']
    mclean_p=read('myc_mclean_tmt_24h.json')['ratio']
    mclean_r=read('myc_late_independent_rna_forecast.json')['independent_RNA']['fold']
    to_fold=lambda logs:[2.**v for v in logs]
    early=[20,40,60,120,240,480]
    panels=[('Carrera RNA','Zeisel_Carrera','m_MYC',[30,90,180],to_fold(carrera[1:]),False),
            ('Zeisel RNA','Zeisel_Carrera','m_MYC',early,to_fold(golan['rna']['MYC']['observed_log2_fold'][1:]),False),
            ('Amit RNA','Amit','m_MYC',early,to_fold(amit[1:]),False),
            ('Golan protein','Golan','cMyc',tracks['native']['Golan']['minutes'][1:],to_fold(golan['protein']['MYC']['observed_log2_fold'][1:]),False),
            ('Gross RNA','Gross_McLean','m_MYC',[1440,2880],[v['RNA_fold'] for v in gross],True),
            ('Gross protein','Gross_McLean','cMyc',[60,240,480,1440,2880],to_fold(gross_protein),True),
            ('McLean RNA','Gross_McLean','m_MYC',[1440],[mclean_r],True),
            ('McLean protein','Gross_McLean','cMyc',[60,1440],[mclean_p['egf_over_pbs_1hr'],mclean_p['egf_over_pbs_24hr']],True)]
    comparisons={}
    for name,cohort,g,times,observed,paired in panels:
        previous=fold(tracks['native'][cohort],g,times,paired)
        comparisons[name]={s:timecourse(observed,previous,fold(tracks[s][cohort],g,times,paired),times) for s in ('shrunk','full')}
    return dict(input_sha256=sources,max_precision_abs_log2=precision,comparisons=comparisons,scorer_sha256=sha(Path(__file__)))


if __name__=='__main__':
    save(RESULTS/'human_myc_rna_transfer_review.json.gz',study())
