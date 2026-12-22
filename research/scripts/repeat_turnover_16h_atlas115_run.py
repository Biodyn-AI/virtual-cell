"""Protect the complete benchmark, recover both physical endpoints, then score and archive."""
from pathlib import Path
import sys
import time


def run(studies,backup,repo):
    root=studies/'2026-12-08-repeat-protein-16h-transfer'
    banks=[root/'originals/public'/(r+'_'+m+'.json') for r in ('direct','residual') for m in ('tabdpt','tabicl','kumo_medium')]
    sources=[root/'gene_identifiers.json',root/'riana_qualification/verified.json',root/'source_scale/verified.json']
    while not all(p.is_file() for p in [*sources,*banks]):time.sleep(20)
    # The unattended waiter imports the exact implementation that enters the
    # issue archive, even if a source-reader check finishes while originals run.
    from repeat_turnover_16h_atlas115_colorado import run as colorado
    from repeat_turnover_16h_atlas115_receivers import boston,verify_issue
    from repeat_turnover_16h_atlas115_recovery import recover
    from repeat_turnover_16h_atlas115_scores import score
    from repeat_turnover_16h_source_scale_score import review
    from repeat_turnover_16h_riana import review as review_riana
    if not (root/'issue_restore.json').is_file():recover(studies,backup,repo,'issue')
    verify_issue(studies,backup)
    if not (root/'outcomes/boston.json').is_file():boston(studies,backup)
    if not (root/'outcomes/colorado.json').is_file():colorado(studies,backup)
    if not (repo/'results/repeat_turnover_16h_atlas115_summary.json').is_file():score(studies,backup,repo)
    if not (root/'source_scale/results.json').is_file():review(studies,backup,repo)
    if not (root/'riana_qualification/results.json').is_file():review_riana(studies,backup,repo)
    if not (root/'result_restore.json').is_file():recover(studies,backup,repo,'result')


if __name__=='__main__':run(*(Path(p).resolve() for p in sys.argv[1:4]))
