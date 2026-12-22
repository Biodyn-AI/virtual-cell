"""Score chromatographic IP3, calcium controls and retrospective RNA against bounded EGF–PLC withdrawals."""
import argparse
from math import isclose, isfinite, log2
from pathlib import Path
from statistics import mean

from forecast_bulk_dag_transfer import workbook_cells
from forecast_egf_plc_ip3 import FRACTIONS, SEAL, forecast_path, registration
from score_flat90_transfer import RESULTS, read_json, require, save, sha
from score_hgf_availability_transfer import compare


def isotope_contrast(treated, control, blank):
    require(treated and control and isfinite(blank) and blank >= 0 and
            all(isfinite(v) and v >= 0 for v in treated + control), 'Invalid isotope counts or blank')
    tr, ct = mean(treated), mean(control)
    corrected = (tr - blank) / (ct - blank) if min(tr, ct) > blank else None
    pairs = [(a - blank) / (b - blank) for a in treated for b in control if min(a, b) > blank]
    return dict(raw_treated=treated, raw_mock=control, blank=blank, raw_fold=tr / ct if ct > 0 else None,
                corrected_fold=corrected, absolute_DPM_difference=tr - ct,
                above_blank_counts=[sum(x > blank for x in treated), sum(x > blank for x in control)],
                pairwise_positive_folds=pairs)


def counts(directory):
    path = directory / 'IP  measurements.xlsx'
    cells = workbook_cells(path, 'Raw  data')
    culture = workbook_cells(path, 'IP3')
    require(cells['A54'] == cells['A62'] == 'IP3  blank', 'Unregistered raw isotope blank')
    primary = {}
    for sec, start in [(30, 42), (60, 46)]:
        rows = range(start, start+4)
        require([' '.join(cells[f'A{r}'].split()) for r in rows] == [f'{s} {sec}' for s in ('E1','C1','E2','C2')],
                'Unconfirmed radioactive sample')
        raw = [cells[f'C{r}'] for r in rows]
        corrected = isotope_contrast(raw[::2], raw[1::2], cells['C54'])
        corrected['later_blank'] = isotope_contrast(raw[::2], raw[1::2], cells['C62'])
        corrected['source_correction_factors'] = [cells[f'D{r}'] for r in rows]
        i = 2 if sec == 30 else 4
        t, c = culture[f'AA{i}'], culture[f'AA{i+1}']
        corrected.update(published_group_total_DPM=[t, c], published_fold=t / c if min(t,c)>0 else None)
        primary[str(sec / 60)] = corrected
    path = directory / '10-05-2013 - LiCl.xlsx'
    readings = [workbook_cells(path, s) for s in ('1st  measurement', '2nd  measurement')]
    summary = workbook_cells(path, 'Both  measurements')
    secondary = {}
    for minute, start in [(15,50),(1,54)]:
        runs = []
        for sheet in readings:
            require(sheet['B63'] == 'IP3  Blank', 'Different LiCl blank')
            rows = range(start,start+4)
            require([' '.join(sheet[f'B{i}'].split()) for i in rows] == [f'{s} {minute}min' for s in ('EGF1','EGF2','C1','C2')],
                    'Unconfirmed LiCl sample')
            raw = [sheet[f'C{i}'] for i in rows]
            t, c = [v for v in raw[:2] if isinstance(v,float)], [v for v in raw[2:] if isinstance(v,float)]
            runs.append(isotope_contrast(t,c,sheet['C63']) if t and c else None)
        v = [summary[f'E{i}'] for i in range(start,start+4)]
        require(all(isinstance(x,float) for x in v), 'Incomplete combined LiCl samples')
        t,c = mean(v[:2]),mean(v[2:])
        secondary[str(float(minute))] = dict(individual_reads=runs,reported_blank_corrected_samples=v,
                    corrected_fold=t/c if min(t,c)>0 else None,absolute_DPM_difference=t-c)
    return dict(acute=primary, LiCl=secondary)


def imaging(path):
    cells = workbook_cells(path, '340  over  380')
    layout = (['X','Y','Z','AA','AB','AC','AD','AE','AF','AG','AH','AI'] if path.name.startswith('EGF1 ') else
              ['Y','Z','AA','AB','AC','AD','AE','AF','AG','AH','AI','AJ'])
    columns = layout[1:-1]
    require(cells[layout[-1]+'2'] == 'Average' and cells[layout[0]+'2'].startswith('Time'), 'Invalid imaging clock or average column')
    require([cells[c+'2'] for c in columns] == [f'ROI {i}' for i in range(2,12)], 'Changed calcium ROI roster')
    trace = []
    for row in range(3,785):
        t, reported = cells.get(layout[0]+str(row)), cells.get(layout[-1]+str(row))
        if isinstance(t,float) and isinstance(reported,float):
            values = [cells[c+str(row)] for c in columns]
            require(isclose(mean(values),reported,abs_tol=1e-6), 'Ratio differs from ten ROIs')
            trace.append([t,reported])
    baseline = mean(v for t,v in trace if .75<=t<1)
    egf,atp = max(v for t,v in trace if 1<=t<=10.75),max(v for t,v in trace if 11<=t<=13)
    require(baseline>0, 'Invalid calcium baseline')
    return dict(trace_minutes_and_mean_ratio=trace, roi_count=len(columns), baseline=baseline, EGF_peak=egf,
                ATP_peak=atp, EGF_fold=egf/baseline, ATP_fold=atp/baseline,
                EGF_over_ATP_excess=(egf-baseline)/(atp-baseline) if atp>baseline else None)


def collateral(arms):
    archive = read_json(RESULTS/'flat90_gse152409_score.json.gz')
    myc = read_json(RESULTS/'myc_late_rna_evaluation.json')['groups']['primary']
    dusp = read_json(RESULTS/'gse152409_dusp6_score.json')['contrasts']['primary']
    targets = read_json(RESULTS/'flat90_gupta_stock_freeze.json')
    rna,protein = {},{}
    for hour in (24,48):
        i = archive['minutes'].index(hour*60)
        observed = {g:c['observed_log2'][i] for g,c in archive['genes'].items() if c.get('observed_log2')}
        observed['MYC'] = log2(next(r['RNA_fold'] for r in myc if r['hour']==hour))
        if hour==24:
            observed['DUSP6'] = dusp['observed_log2']
        rna[str(hour)] = {}
        for label,model in arms.items():
            run = model['cohorts']['18']
            i = run['minutes'].index(hour*60)
            curve = run['by_EGF_ng_ml']['10']['rna_log2_vs_vehicle']
            panels = {}
            for name,roster in [('all_89',targets['target_ids']),('persistent',targets['repeat_misses']),
                                ('MYC',['MYC']),('DUSP6',['DUSP6'])]:
                obs = {g:observed[g] for g in roster if observed.get(g) is not None}
                if obs:
                    panels[name] = compare(obs,{g:curve[g][i] for g in obs})
            rna[str(hour)][label] = panels
    offset_path = RESULTS/'hgf_availability_gross_transfer.json.gz'
    offset = read_json(offset_path)['common_signal_offset_nmol']
    signals = read_json(RESULTS/'gross_rppa_erk_score.json')['timepoints']
    for label,model in arms.items():
        run = model['cohorts']['18']
        treatment,control = [run['by_EGF_ng_ml'][k]['ppERK'] for k in ('10','0')]
        protein[label] = [dict(hour=r['hours'],observed_log2=r['observed_log2'],
                     modeled_log2=log2((treatment[i]+offset)/(control[i]+offset)))
                     for r in signals for i in [run['minutes'].index(60*r['hours'])]]
    return dict(RNA=rna,ppERK=protein,common_offset_nmol=offset,offset_source_sha256=sha(offset_path))


def score(directory,seal):
    require(sha(SEAL)==seal and registration(directory)==read_json(SEAL), 'Unsealed measurements')
    observed = counts(directory)
    variants = {label:read_json(forecast_path(label)) for label in FRACTIONS}
    evaluation = {}
    for label,model in variants.items():
        evaluation[label] = {}
        for h in (23,28):
            run = model['cohorts'][str(h)]
            t,c = [run['by_EGF_ng_ml'][k]['IP3'] for k in ('10','0')]
            predicted = {str(float(m)):a/b for m,a,b in zip(run['minutes'][1:],t[1:],c[1:])}
            panels = {}
            for study,records in observed.items():
                valid = {m:log2(r['corrected_fold']) for m,r in records.items() if r.get('corrected_fold')}
                panels[study] = compare(valid,{m:log2(predicted[m]) for m in valid}) if valid else None
            evaluation[label][str(h)] = dict(IP3_predicted_folds=predicted,panels=panels)
    return dict(seal_sha256=seal,isotope=observed,IP3_comparisons=evaluation,Gross=collateral(variants),
                calcium={str(d):imaging(directory/f) for d,f in [(10,'EGF1 10ng-ml.xlsx'),(100,'EGF4  100ng-ml.xlsx')]},
                reviewer_sha256=sha(Path(__file__)))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('seal')
    args = parser.parse_args()
    path = RESULTS/'egf_plc_ip3_calcium_rna_score.json.gz'
    save(path,score(args.directory,args.seal))
    print(sha(path))
