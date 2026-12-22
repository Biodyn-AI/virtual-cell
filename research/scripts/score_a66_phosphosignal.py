"""Measure downstream phosphorylation responses in the original A66 lipid cultures."""
import argparse
from pathlib import Path
from statistics import mean

from fit_pip3_a66_transfer import CONDITIONS, workbook_cells
from forecast_class_i_a66 import stimulus_excess_ratio
from score_flat90_transfer import RESULTS, read_json, require, save, sha


def summarize_blots(experiments):
    excess=[stimulus_excess_ratio(r['D-1'],r['D-0'],r['A-1'],r['A-0']) for r in experiments]
    direct=[r['A-1']/r['D-1'] for r in experiments]
    return dict(experiments=experiments,stimulated_excess_by_experiment=excess,treated_EGF_ratio_by_experiment=direct,
                mean_excess_ratio=mean(excess),mean_treated_EGF_ratio=mean(direct))


def analyze(workbook):
    require(sha(workbook)=='6a0e1c5158a3c108d50b7ad5de2951659745a0c6436d70bae8716fa4316ce072','Different immunoblots')
    native=RESULTS/'class_i_pi3k_a66_tight.json.gz';fitted=RESULTS/'class_i_a66_lipid_transfer_tight.json.gz'
    vehicle=read_json(native)['residuals']['1.0'];calibrated=read_json(fitted)
    (drug,)=calibrated['residuals'].values();one=calibrated['minutes'].index(1.)
    markers={}
    for label,sheet,column,header,projection in [('AKT_S473','AKT 308-473','C','AKT-473','ppAKT_nmol'),
           ('ERK_activation','PEGFR-MAPK','C','p-MAPK','ppERK_nmol'),('AKT_T308','AKT 308-473','B','AKT-308',None)]:
        cells=workbook_cells(workbook,sheet)
        require([cells['A1'].strip(),cells['A10'].strip()]==['23rd  experiment','24th  experiment']
                and cells[column+'2']==header,'Unexpected phosphosite sheet')
        experiments=[]
        for first in (3,12):
            source={}
            for condition,j in zip(CONDITIONS,(first,first+1,first+3,first+4)):
                require(cells['A'+str(j)].strip()==condition,'Unresolved blot arm')
                source[condition]=cells[column+str(j)]
            experiments.append(source)
        row=summarize_blots(experiments)
        if projection:
            predicted={k:arm[condition][projection][one] for k,arm,condition in
                       [('D-0',vehicle,'mock'),('D-1',vehicle,'EGF'),('A-0',drug,'mock'),('A-1',drug,'EGF')]}
            row['model']=summarize_blots([predicted])
        markers[label]=row
    return dict(markers=markers,minutes=1,source_sha256={p.name:sha(p) for p in (workbook,native,fitted,Path(__file__))},
                units='Original loading-normalized phosphoblots. Modeled ppAKT sums seven certain dual-phosphorylated forms.')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('source',type=Path)
    args=cli.parse_args();save(RESULTS/'class_i_a66_phosphosignal_transfer.json.gz',analyze(args.source))
