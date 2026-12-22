"""Check primary HGF contrasts directly and describe each feature's probe and intensity context."""
import argparse
import csv
import gzip
from collections import defaultdict
from pathlib import Path
from statistics import stdev
import tarfile

from score_chodosh_hgf_rna import CEL, MATRIX, REGISTRATION, SOURCE_IDS
from score_flat90_transfer import RESULTS, read_json, require, save, sha


def review(source):
    score_path=RESULTS/'chodosh_hgf_rna_score.json.gz'
    registered,score=read_json(REGISTRATION),read_json(score_path)
    require(sha(REGISTRATION)==score['enrollment_sha256'] and sha(source/CEL)==SOURCE_IDS[CEL]
            and sha(source/MATRIX)==SOURCE_IDS[MATRIX],'Changed study source or scored registration')
    sample_order=registered['sample_order']
    groups={d:[sample_order.index(s) for s in v] for d,v in registered['groups'].items()}
    targets=registered['probe_to_symbol'];measures={};all_control_means=[]
    with gzip.open(source/MATRIX,'rt') as f:
        rows=csv.reader(f,delimiter='\t')
        for row in rows:
            if row==['!series_matrix_table_begin']:
                break
        require(next(rows)==['ID_REF',*sample_order],'Unexpected matrix columns')
        for row in rows:
            if row==['!series_matrix_table_end']:
                break
            signal=list(map(float,row[1:]))
            control=sum(signal[i] for i in groups['0'])/len(groups['0'])
            all_control_means.append(control)
            if row[0] in targets:
                measures[targets[row[0]]]={d:[signal[i] for i in indices] for d,indices in groups.items()}
    probes=defaultdict(set)
    with tarfile.open(source/CEL) as tar:
        members=[m for m in tar.getmembers() if m.name.endswith('_probe_tab.txt.gz')]
        require(len(members)==1,'Ambiguous raw platform probe definition')
        with gzip.open(tar.extractfile(members[0]),'rt') as stream:
            for row in csv.DictReader(stream,delimiter='\t'):
                gene=targets.get(row['Probe Set Name'])
                if gene:
                    probes[gene].add((row['Probe X'],row['Probe Y']))
    context={};errors=[]
    for gene,values in measures.items():
        controls=values['0'];average=sum(controls)/len(controls)
        observed={d:sum(v)/len(v)-average for d,v in values.items() if d!='0'}
        errors.extend(abs(y-score['primary']['observed'][d][gene]) for d,y in observed.items())
        lower=sum(y<average for y in all_control_means);tied=sum(y==average for y in all_control_means)
        context[gene]=dict(control_log2=controls,mean_control=average,control_range=max(controls)-min(controls),
                           percentile_of_24092_control_means=100*(lower+.5*tied)/len(all_control_means),
                           distinct_probe_coordinates=len(probes[gene]),means_vs_zero=observed,
                           treated_group_sd={d:stdev(v) for d,v in values.items() if d!='0'})
    require(len(all_control_means)==24092 and len(errors)==89*5 and max(errors)<1e-10,'Independent contrast replay failed')
    return dict(feature_context=context,features=len(all_control_means),physical_ids=registered['groups'],
                contrast_reconstructions=len(errors),max_absolute_reconstruction_error=max(errors),
                score_sha256=sha(score_path),scorer_sha256=sha(Path(__file__)))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source',type=Path)
    save(RESULTS/'chodosh_hgf_feature_context.json.gz',review(cli.parse_args().source))
