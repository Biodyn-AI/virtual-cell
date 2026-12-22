"""Study-balanced RNA reliability and retrospective cross-validation of a two-study reporting rule."""
from collections import defaultdict
from pathlib import Path
from statistics import mean

from score_flat90_transfer import RESULTS,read_json,require,save,sha

TIE=1e-6


def study_means(comparisons):
    groups=defaultdict(list)
    for row in comparisons:
        groups[row['study']].append(row)
    output={}
    for s,rows in groups.items():
        m=mean(r['model_mae'] for r in rows);c=mean(r['constant_mae'] for r in rows)
        output[s]=dict(model=m,constant=c,gain=c-m,conditions=len(rows))
    return output


def choose_dynamic(groups,held_out):
    return sum(r['gain']>TIE for s,r in groups.items() if s!=held_out)>=2


def review():
    path=RESULTS/'flat_rna_four_study_coverage.json.gz';source=read_json(path)
    require(source['practical_tie_threshold_abs_log2']==TIE,'Unexpected reliability tie rule')
    genes={g:study_means(v['comparisons'].values()) for g,v in source['genes'].items()}
    memberships=sorted({s for r in genes.values() for s in r})
    evidence={n:sorted(g for g,rows in genes.items() if sum(v['gain']>TIE for v in rows.values())>=n) for n in range(1,5)}
    tests={}
    for held in memberships:
        eligible={g:v[held] for g,v in genes.items() if held in v}
        dynamic=[g for g in eligible if choose_dynamic(genes[g],held)]
        m=mean(v['model'] for v in eligible.values());c=mean(v['constant'] for v in eligible.values())
        gated=mean(v['model'] if g in dynamic else v['constant'] for g,v in eligible.items())
        tests[held]=dict(measured=len(eligible),dynamically_reported=len(dynamic),genes=dynamic,constant_mae=c,
                         unrestricted_model_mae=m,two_donor_rule_mae=gated,
                         reported_wins=sum(eligible[g]['gain']>TIE for g in dynamic),
                         reported_losses=sum(eligible[g]['gain']<-TIE for g in dynamic))
    macro={k:mean(s[k] for s in tests.values()) for k in ('constant_mae','unrestricted_model_mae','two_donor_rule_mae')}
    return dict(eligibility='Average errors across every eligible comparison inside a recipient study before counting wins',
                source_sha256=sha(path),threshold_abs_log2=TIE,genes=genes,positive_studies=evidence,leave_one_study_out=tests,
                equal_study_average=macro,reviewer_sha256=sha(Path(__file__)))


if __name__=='__main__':
    save(RESULTS/'flat_rna_study_balanced_reliability.json.gz',review())
