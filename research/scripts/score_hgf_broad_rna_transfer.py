"""Test HGF forecasts against authenticated gene-summed RNA from a withheld treatment arm."""
import argparse
import csv
import gzip
from math import fsum,isfinite,log2
from pathlib import Path
from statistics import mean

from score_dusp6_gse152409 import GENE, GENES_SHA, TRANSCRIPTS
from score_dusp6_hgf import groups
from score_myc_late_rna import MYC,REFS
from score_flat90_transfer import RESULTS, read_json,require,save,sha

SEAL=RESULTS/'hgf_broad_rna_external_seal.json'
SEAL_SHA='a051c781e4b8aa347d5474c232f9a8558858f3f0b8fd64bbdf12a45e186dbab4'


def gene_contrast(controls,treated):
    require(controls and treated and all(isfinite(x) and x>=0 for x in controls+treated),'Invalid TPM')
    c,e=mean(controls),mean(treated)
    return dict(eligible=min(controls+treated)>=1.,log2=log2(e/c) if min(c,e)>0 else None,
                pairwise_log2=[log2(b/a) if min(a,b)>0 else None for a in controls for b in treated])


def read_libraries(directory,genome,refs):
    sources=read_json(RESULTS/'dusp6_hgf_observation.json')['library_records']
    by_id={v['gencode_id']:g for g,v in refs.items()}
    require(len(by_id)==len(refs),'Ambiguous gene correspondence')
    with gzip.open(genome,'rt') as file:
        verified={g:set() for g in refs}
        for line in file:
            fields=line.rstrip('\n').split('\t');g=by_id.get(fields[0])
            if g:
                require(fields[1] in refs[g]['accepted_symbols'],'Reference gene symbol conflict')
                verified[g].add(fields[4])
        require(all(set(r['transcripts'])==verified[g] for g,r in refs.items()),'Reference transcript mismatch')
    libraries={}
    for accession,source in sources.items():
        file=directory/source['url'].split('/')[-1]
        require(sha(file)==source['gzip_sha256'] and file.stat().st_size==source['gzip_bytes'],'Physical source changed')
        per_gene={g:{} for g in refs}
        with gzip.open(file,'rt') as stream:
            reader=csv.reader(stream,delimiter='\t')
            require(next(reader)==['target_id','length','eff_length','est_counts','tpm'],'Unexpected quantification format')
            for row in reader:
                tags=row[0].split('|')
                if len(tags)<2 or tags[1] not in by_id:
                    continue
                g=by_id[tags[1]]
                require(tags[5] in refs[g]['accepted_symbols'] and tags[0] not in per_gene[g],'Duplicated or conflicting transcript')
                value=float(row[4]);require(isfinite(value) and value>=0,'Invalid TPM')
                per_gene[g][tags[0]]=value
        require(all(set(obs)==verified[g] for g,obs in per_gene.items()),'Missing gene transcript')
        libraries[accession]={g:fsum(values.values()) for g,values in per_gene.items()}
        require(abs(libraries[accession]['DUSP6']-source['DUSP6_sum_TPM'])<1e-8,'Earlier DUSP6 sum differs')
    return libraries


def score(directory):
    require(sha(SEAL)==SEAL_SHA,'Forecast or source seal changed')
    seal=read_json(SEAL)
    for name,digest in seal['sha256'].items():
        base=RESULTS.parent/'docs' if name.endswith('.md') else RESULTS
        require(sha(base/name)==digest,'Enrolled artifact changed')
    genes=read_json(RESULTS/'flat90_gupta_stock_freeze.json')
    registered=read_json(RESULTS/'flat90_external_registration.json.gz')['genes']
    refs={g:registered[g] for g in genes['target_ids']}
    refs.update(MYC=dict(gencode_id=MYC,transcripts=list(REFS),accepted_symbols=['MYC']),
                DUSP6=dict(gencode_id=GENE,transcripts=list(TRANSCRIPTS),accepted_symbols=['DUSP6']))
    genome=directory/'wgEncodeGencodeAttrsV24.txt.gz'
    require(sha(genome)==GENES_SHA,'Annotation changed')
    libraries=read_libraries(directory,genome,refs)
    future=read_json(RESULTS/'hgf_broad_rna_tight.json.gz')
    egf_file=RESULTS/'flat90_gse152409_score.json.gz';egf=read_json(egf_file)
    output={}
    for nominal,label in ((False,'clean'),(True,'all_nominal')):
        output[label]={}
        for h in (24,48):
            controls,treated=groups(h,nominal);i=future['minutes'].index(h*60)
            observations={g:gene_contrast([libraries[str(s)][g] for s in controls],[libraries[str(s)][g] for s in treated]) for g in refs}
            forecasts={'constant':{g:0. for g in refs}}
            forecasts.update({name:{g:y[i] for g,y in v['log2_vs_pbs']['HGF'].items()} for name,v in future['models'].items()})
            forecasts['simulated_EGF']={g:y[i] for g,y in future['models']['pol2']['log2_vs_pbs']['E'].items()}
            scores={}
            for key,panel in [('all',genes['target_ids']),('persistent',genes['repeat_misses']),('MYC',['MYC']),('DUSP6',['DUSP6']),('RPS6KA2',['RPS6KA2'])]:
                admitted=[g for g in panel if observations[g]['eligible']]
                scores[key]={}
                for model,projection in forecasts.items():
                    errors={g:abs(observations[g]['log2']-projection[g]) for g in admitted}
                    scores[key][model]=dict(n=len(errors),mae=mean(errors.values()) if errors else None,gene_mae=errors,
                                            wins=sum(abs(observations[g]['log2'])-error>1e-6 for g,error in errors.items()))
            # Empirical EGF uses previously released clean time-matched observations with shared PBS.
            eligible=[g for g in genes['target_ids'] if observations[g]['eligible'] and egf['genes'][g]['observed_log2'][egf['minutes'].index(60*h)] is not None]
            secondary={m:mean(abs(observations[g]['log2']-(egf['genes'][g]['observed_log2'][egf['minutes'].index(60*h)] if m=='measured_EGF'
                               else forecasts[m][g])) for g in eligible) for m in ('measured_EGF','pol2','constant')}
            output[label][h]=dict(PBS=controls,HGF=treated,measurements=observations,scores=scores,
                                  empirical_comparison=dict(n=len(eligible),genes=eligible,mae=secondary))
    return dict(seal_sha256=SEAL_SHA,annotation_sha256=GENES_SHA,empirical_EGF_sha256=sha(egf_file),
                samples=libraries,windows=output,scorer_sha256=sha(Path(__file__)))


if __name__=='__main__':
    cmd=argparse.ArgumentParser(description=__doc__);cmd.add_argument('source',type=Path);args=cmd.parse_args()
    save(RESULTS/'hgf_broad_rna_external_score.json.gz',score(args.source))
