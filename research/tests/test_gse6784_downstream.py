import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import score_gse6784_downstream as assay


def test_primary_prefers_unique_at_else_every_gene_specific_s_at():
    assert assay.primary_probes('CCND1') == ['208712_at']
    assert assay.primary_probes('CCND2') == ['200951_s_at', '200952_s_at', '200953_s_at']
    assert assay.primary_probes('CCND3') == ['201700_at']
    assert assay.primary_probes('JUN') == ['213281_at']


def test_within_probe_baselines_then_equal_probe_median_at_each_time():
    signals = {'a': [2, 4], 'b': [20, 160], 'c': [1000, 4000]}
    assert assay.median_probe_fold(signals, ['a', 'b', 'c']) == pytest.approx([1, 4])
    assert assay.median_probe_fold(signals, ['a', 'c'])[1] == pytest.approx(math.sqrt(8))


def test_assembled_forecasts_check_context_variants_and_reference_readings():
    from score_gse6784_downstream import summarize_forecasts
    ref = {variant: {gene: {'rna_fold': [1] * 7} for gene in ['FOS', 'MYC']}
           for variant in assay.VARIANTS}
    parts = [{'variant': variant, 'source_sha256': 'source', 'sbml_sha256': variant,
              'bolus_EGF_nM': 3.12, 'dusp6_fit_sha256': 'fit', 'preparation_scaled_error': 0,
              'cohorts': {'amit_rna': {'minutes': assay.MINUTES, 'hours_without_added_ligand': 24,
                                        'all_state_scaled_error': 0,
                                        'readings': {g: {'own_initial_fold': [1] * 7}
                                                     for g in [*assay.PROBES, 'FOS', 'MYC']}}}}
             for variant in assay.VARIANTS]
    assert summarize_forecasts(parts, ref)['models']['native']['JUN']['rna_fold'] == [1] * 7
    parts[0]['cohorts']['amit_rna']['readings']['FOS']['own_initial_fold'][1] = 1.01
    with pytest.raises(ValueError, match='REPLAY'):
        summarize_forecasts(parts, ref)
    parts[0]['cohorts']['amit_rna']['readings']['FOS']['own_initial_fold'][1] = 1
    parts[0]['cohorts']['amit_rna']['hours_without_added_ligand'] = 20
    with pytest.raises(ValueError, match='CONTEXT'):
        summarize_forecasts(parts, ref)


def test_platform_requires_agreement_of_symbols_and_entrez_even_for_shared_suffixes():
    import gzip
    rows = ['!platform_table_begin', 'ID\tGene symbol\tGene ID\tGenBank Accession']
    for gene, probes in assay.PROBES.items():
        rows.extend(f'{probe}\t{gene}\t{assay.ENTREZ[gene]}\t' for probe in probes)
    rows.append('!platform_table_end')
    payload = ('\n'.join(rows) + '\n').encode()
    assert set(assay.annotation_rows(gzip.compress(payload))['CCND2']) == set(assay.PROBES['CCND2'])
    with pytest.raises(ValueError, match='TARGET_MAPPING'):
        assay.annotation_rows(gzip.compress(payload.replace(b'\tCCND2\t894', b'\tCCND2 /// X\t894')))


def test_malformed_downstream_forecasts_cannot_open_outcomes(tmp_path, monkeypatch):
    import json
    models = {arm: {gene: {'rna_fold': [1] * 7} for gene in assay.PROBES} for arm in assay.VARIANTS}
    del models['native']['JUN']
    frozen = {'rna_minutes': assay.MINUTES, 'deprivation_hours': 24, 'bolus_nM': 3.12,
              'parent_amit_forecast_sha256': assay.REFERENCE_SHA, 'models': models}
    path = tmp_path / 'forecast'
    path.write_text(json.dumps(frozen))
    monkeypatch.setattr(assay, 'download', lambda *args: pytest.fail('premature outcome access'))
    with pytest.raises(ValueError, match='FORECAST_SHA'):
        assay.evaluate(path, '0' * 64)
    with pytest.raises(ValueError, match='COMPLETE_PANEL'):
        assay.evaluate(path, assay.sha(path.read_bytes()))
