"""Retrospective 24h pathway ablations for the DUSP6 response under full RNA gains."""
import argparse
from hashlib import sha256
import math

from fit_erk_rna_response import forecast
from forecast_combined_cell_cycle import combined_model
from native_rna_coverage import RESULTS, read, write
from vhcell.flat_rna_promoters import apply_flat_promoters

GROUPS = {
    'erk_cascade': ('BRAF','RAF1','MAP2K1','MAP2K2','MAPK1','MAPK3','RPS6KA2','RPS6KA3','RPS6KA4'),
    'raf': ('BRAF','RAF1'),
    'braf': ('BRAF',),
    'raf1': ('RAF1',),
    'mek': ('MAP2K1','MAP2K2'),
    'erk': ('MAPK1','MAPK3'),
    'rsk': ('RPS6KA2','RPS6KA3','RPS6KA4'),
    'translation_initiation': ('EIF4E','EIF4EBP1'),
    'cycle': ('CCNB1','CCNE2','CDC20','CDC25B','CDC25C','CDK2','CDK4','CDKN1B','E2F1','E2F3','RB1','SKP2','WEE1'),
}


def mask_group(gains, group):
    if not set(GROUPS[group]) <= gains.keys():
        raise ValueError('Ablation includes unregistered promoter')
    return dict(gains,**dict.fromkeys(GROUPS[group],0.))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('group',choices=GROUPS)
    group = p.parse_args().group
    fit = RESULTS/'flat90_full_fit.json.gz'
    digest = sha256(fit.read_bytes()).hexdigest()
    if digest != '4ef22ae404d9d5e1a64666c013c4e0086e6cde8a4abf99f9e0a48d6619663425':
        raise ValueError('Unexpected full-gain development fit')
    parent,_ = combined_model()
    sbml = apply_flat_promoters(parent,mask_group(read(fit)['gains'],group))
    assay = forecast(sbml,['DUSP6','FOS','MYC'],'GSE282654')
    panel = assay['models']['erk_gene_gain']
    write(RESULTS/('flat90_feedback_'+group+'.json.gz'),
          dict(group=group,disabled_gains=GROUPS[group],fit_sha256=digest,sbml_sha256=assay['sbml_sha256'],
               series=assay['series'],rna_minutes=assay['rna_minutes'],reference='time-matched PBS',
               all_state_precision=assay['all_state_precision'],rna_log2={g:math.log2(r['rna_fold'][-1]) for g,r in panel.items()}))
