"""Test the preregistered FOXO3 EGF/A66 difference on the authors’ labelled RNA measurements."""
import argparse
import gzip
from hashlib import sha256
import math
from pathlib import Path
from statistics import mean
import xml.etree.ElementTree as ET

from native_rna_coverage import RESULTS, read, write
from score_dusp6_gse282654 import soft_fields
from score_dusp6_gse69822 import MINUTES, cohort_metadata


def contrasts(values):
    def change(condition,minute):
        return math.log2(values[condition,minute][0]/values[condition,0][0])
    rows = {}
    for minute in MINUTES[1:]:
        a,sa = values['A66',minute]; a0,sa0 = values['A66',0]
        w,sw = values['WT',minute]; w0,sw0 = values['WT',0]
        interval = None
        if min(a-sa,a0-sa0,w-sw,w0-sw0)>0:
            interval = [math.log2((a-sa)/(a0+sa0))-math.log2((w+sw)/(w0-sw0)),
                        math.log2((a+sa)/(a0-sa0))-math.log2((w-sw)/(w0+sw0))]
        rows[minute] = dict(vehicle_log2=change('WT',minute),inhibitor_log2=change('A66',minute),
                            difference_log2=change('A66',minute)-change('WT',minute),mean_plus_minus_sd_interval=interval)
    return dict(times=rows,mean_40_90_difference_log2=mean(rows[t]['difference_log2'] for t in (40,90)),
                a66_only_300_vs_0_log2=math.log2(values['A66 no EGF',300][0]/values['A66',0][0]),
                egf_vs_a66_only_at_300_log2=math.log2(values['A66',300][0]/values['A66 no EGF',300][0]))


def metadata(path):
    body = path.read_bytes()
    wt = cohort_metadata(body)
    inhibitor = []
    for record in body.decode().split('^SAMPLE = ')[1:]:
        fields = soft_fields('^SAMPLE = '+record)
        gsm = fields['^SAMPLE'][0]
        index = int(gsm.removeprefix('GSM'))-1709533
        if not 0<=index<21:
            continue
        alone = index>=18
        minute = 300 if alone else MINUTES[index//3]
        rep = index%3+1
        expected_title = f'MCF10a A66'+(' no EGF' if alone else '')+f'_t={minute}_replicate{rep}'
        expected_condition = ('no EGF + A66' if alone else ('no EGF' if minute==0 else 'EGF Stimulation')+' + A66 (20min preincubation)')
        chars = fields['!Sample_characteristics_ch1']
        description = ' '.join(fields['!Sample_description'])
        if (fields['!Sample_title']!=[expected_title] or fields['!Sample_series_id']!=['GSE69822'] or
                not {'genotype: WT','cell line: MCF10a','condition: '+expected_condition}.issubset(chars) or
                not all(term in description for term in ('18h','20 min with A66 (2uM)','EGF (10ng/ml)','300 min without EGF'))):
            raise ValueError('Unresolved A66 treatment group '+gsm)
        times = [s for s in chars if s.startswith('timepoint: ')]
        if len(times)!=1:
            raise ValueError('Unresolved characteristic clock '+gsm)
        characteristic = int(times[0].partition(': ')[2].split()[0])
        inhibitor.append(dict(gsm=gsm,title=expected_title,title_minute=minute,characteristic_minute=characteristic,
                              conflict=characteristic!=minute,egf_arm=not alone))
    if len(inhibitor)!=21 or sum(x['conflict'] for x in inhibitor)!=18:
        raise ValueError('Source’s documented A66 clock discrepancies changed')
    return dict(wt=wt['samples'],inhibitor=inhibitor,sha256=wt['sha256'])


def original_clocks(xml,registered):
    by_sample = {r['gsm']:r['title'] for r in registered}
    rows = {}
    for package in ET.parse(xml).iter('EXPERIMENT_PACKAGE'):
        experiment = package.find('EXPERIMENT')
        sample = experiment.get('alias')
        if sample not in by_sample:
            continue
        expected = by_sample[sample].replace(' ','_').replace('=','').replace('replicate','rep')+'.fastq.gz'
        sources = [f for f in package.iter('SRAFile') if f.get('supertype')=='Original']
        if (sample in rows or experiment.find('STUDY_REF').get('accession')!='SRP059431' or len(sources)!=1
                or sources[0].get('filename')!=expected):
            raise ValueError('Original manuscript FASTQ identity disagrees with the GEO title for '+sample)
        rows[sample] = dict(sample=sample,experiment=experiment.get('accession'),run=next(package.iter('RUN')).get('accession'),
                            filename=expected,md5=sources[0].get('md5'))
    if rows.keys()!=by_sample.keys():
        raise ValueError('Not all registered A66 libraries were confirmed by the submitting filenames')
    return [rows[s] for s in sorted(rows)]


def run(args):
    models = {arm:read(RESULTS/('foxo3_'+arm+'_all.json.gz'))['sbml_sha256'] for arm in ('suppressive','turnover')}
    groups = metadata(args.soft)
    prior = read(RESULTS/'flat90_gse69822_score.json.gz')
    expected = prior['source']['source_sha256']['rpkm']
    if sha256(args.rpkm.read_bytes()).hexdigest()!=expected:
        raise ValueError('Source expression table differs from its original archived release')
    gene = prior['genes']['FOXO3']['stable_id']
    values = {}
    with gzip.open(args.rpkm,'rt') as stream:
        if next(stream).strip()!='id hgnc_symbol Condition time RPKM SD':
            raise ValueError('Unexpected published expression columns')
        for line in stream:
            if not line.startswith(gene+' '):
                continue
            ident,symbol,rest = line.strip().split(' ',2)
            condition,minute,abundance,sd = rest.rsplit(' ',3)
            if ident!=gene or symbol!='FOXO3':
                raise ValueError('Inconsistent stable gene identifier')
            if condition not in ('A66','WT','A66 no EGF'):
                continue
            key = condition,int(minute)
            value,error = float(abundance),float(sd)
            if key in values or not math.isfinite(value) or value<=0 or not math.isfinite(error) or error<0:
                raise ValueError('Duplicate or unusable FOXO3 group')
            values[key] = value,error
    if set(values)!={(c,t) for c in ('WT','A66') for t in MINUTES}|{('A66 no EGF',300)}:
        raise ValueError('Missing author-labelled FOXO3 groups')
    protocol = RESULTS.parent/'docs/FOXO3_PI3K_INHIBITOR_PLAN.md'
    return dict(gene='FOXO3',stable_id=gene,model_sha256=models,unchanged_driver_null_log2=0.,
                assay_sha256=expected,protocol_sha256=sha256(protocol.read_bytes()).hexdigest(),sample_metadata=groups,
                group_mean_reported_sd=[dict(condition=c,minute=t,mean=v,sd=e) for (c,t),(v,e) in sorted(values.items())],
                **contrasts(values))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    study = p.add_mutually_exclusive_group(required=True)
    study.add_argument('--rpkm',type=Path)
    study.add_argument('--run-clock',type=Path)
    p.add_argument('--soft',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args = p.parse_args()
    if args.run_clock is not None:
        groups = metadata(args.soft)
        confirmed = original_clocks(args.run_clock,groups['inhibitor'])
        record = dict(project='SRP059431',sra_xml_sha256=sha256(args.run_clock.read_bytes()).hexdigest(),
                      geo_soft_sha256=groups['sha256'],confirmed=confirmed)
    else:
        record = run(args)
    write(args.output,record)
