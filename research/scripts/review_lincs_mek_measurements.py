"""Compare the frozen MEK forecasts across measured landmark processing scales."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from review_lincs_level3 import observations, read_archive, summarize_panel
from score_lincs_mek_challenge import ROOT, STANDARD, panels_and_windows


def aggregate_raw(design, plate_contrasts, scale):
    # The original two studies have one eligible drug well per plate and dose.
    # Require equal target membership before giving each physical plate one vote.
    curves={gene:{} for gene in design['gene_to_entrez']}
    for hour in design['hours']:
        plates=[p for p,s in design['plates'].items() if s['hours']==hour]
        for dose in design['doses_uM']:
            samples=[plate_contrasts[p][str(dose)][scale] for p in plates]
            if any(set(row)!=set(design['gene_to_entrez'].values()) for row in samples):
                raise ValueError('Incomplete registered targets on eligible Level 2 plate')
            for gene,entrez in design['gene_to_entrez'].items():
                curves[gene][hour,dose]=median(row[entrez] for row in samples)
    return curves


def matched_wells(registered, kept):
    if not set(kept)<=registered or any(r['qc_pass'] not in ('0','1') for r in kept.values()):
        raise ValueError('Unrecognized reprocessed physical well or QC flag')
    return registered-set(kept),{w for w,r in kept.items() if r['qc_pass']=='0'}


def review(work):
    out=ROOT/'results'
    model,model_sha=read_archive(out/'lincs_mek_kinase_forecast.json.gz',STANDARD)
    primary,primary_sha=read_archive(out/'lincs_mek_drug_response.json.gz')
    if primary['native_sha256']!=model_sha:
        raise ValueError('Different June primary forecast')
    reviewed={}
    for drug,plates in model['plates'].items():
        design=dict(model,plates=plates)
        june,june_sha=read_archive(work/f'lincs_{drug.lower()}_level3_wells.json.gz',primary['source_sha256'][drug])
        raw,raw_sha=read_archive(work/f'lincs_{drug.lower()}_level2_wells.json.gz')
        later,later_sha=read_archive(work/f'lincs_{drug.lower()}_level3_2020_wells.json.gz')
        if any(x['sources']['forecast_sha256']!=model_sha or x['sources']['treatment']!=drug for x in (raw,later)):
            raise ValueError('Different compound or predictions')
        missing,flagged=matched_wells(set(june['sources']['wells']),later['sources']['instinfo']['kept'])
        panels,windows=panels_and_windows(design,drug)
        scales={}
        for label,archive,drop in [('june_matched',june,missing),('2020',later,set()),
                                  ('june_matched_qc',june,missing|flagged),('2020_qc',later,flagged)]:
            scales[label]=observations(design,archive['genes'],drop)
        raw_curves,raw_coverage=observations(design,raw['genes'],set())
        if raw_curves!=aggregate_raw(design,raw['centered_plate_contrasts'],'raw_log2_vs_vehicle'):
            raise ValueError('Original physical intensities diverge from plate contrast readback')
        scales['raw2']=(raw_curves,raw_coverage)
        scales['raw2_landmark_centered']=(aggregate_raw(design,raw['centered_plate_contrasts'],'centered_log2_vs_vehicle'),raw_coverage)
        summaries={}
        for label,(curves,coverage) in scales.items():
            folds={gene:{f'{h}:{d}':v for (h,d),v in values.items()} for gene,values in curves.items()}
            blocks={w:{p:summarize_panel(curves,primary['drugs'][drug]['forecasts'],target,clocks)
                       for p,target in panels.items()} for w,clocks in windows.items()}
            summaries[label]=dict(summaries=blocks,coverage=coverage,measured_log2=folds)
        reviewed[drug]=dict(analyses=summaries,missing=sorted(missing),failed_qc=sorted(flagged),
                            source_sha256={'june':june_sha,'broad':later_sha,'level2':raw_sha})
    return dict(drugs=reviewed,primary_response_sha256=primary_sha,reviewer_sha256=sha256(Path(__file__).read_bytes()).hexdigest())


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('work',type=Path)
    args=cli.parse_args()
    payload=gzip.compress(json.dumps(review(args.work),allow_nan=False,sort_keys=True,separators=(',',':')).encode(),mtime=0)
    dest=ROOT/'results/lincs_mek_processing_sensitivities.json.gz'
    if dest.exists() and dest.read_bytes()!=payload:
        raise ValueError('Different measurement sensitivity already exists')
    dest.write_bytes(payload)
    print(sha256(payload).hexdigest())
