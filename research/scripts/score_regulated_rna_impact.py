"""Score locked MYC/FOS module combinations across the previous GSE69822 panel."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from score_gse69822_regulated_rna import gene_metrics
from vhcell.rna_reporters import select_rna, rna_trace
from vhcell.signaling import LIGANDS

MINUTES = [0, 15, 40, 90, 180, 300]
MATERIAL_DELTA = .001
KNOWN_MODULES = {'DUSP6', 'MYC', 'FOS'}
PINS = {
    'results/gse69822_regulated_rna_score.json': '8d6b959af664911ae81cad78d81ced8ef8613160994d1f826ca4e444c56e7886',
    'results/gse69822_regulated_rna_forecasts.json': 'b0bf66a7e1c36d2967d38d9be03489d8cfcb8023b49e954086ed592b24b5dabe',
    'results/myc_transcription_gain_fit.json': '092f40715b1d1ddca45e57922354605c4b9d8479234aeed3af0dbb961f007481',
    'results/fos_refractory_gse69822_fit.json': 'c64de0f0c7265914e44617db6159420a9738a38b59f3297160ac7dd4545fddba',
    'results/dusp6_memory_candidate.json': 'a9d63e69f3a2c0955228e0aff9a70491b981d188893ea320e0310bcc7e128a8a',
}


def summarize_group(scores, names):
    methods = {}
    for method in scores[names[0]]:
        improved, worsened = [], []
        for name in names:
            delta = scores[name][method]['mae_log2'] - scores[name]['background']['mae_log2']
            if delta < -MATERIAL_DELTA:
                improved.append(name)
            if delta > MATERIAL_DELTA:
                worsened.append(name)
        methods[method] = dict(
            macro_mae_log2=mean(scores[n][method]['mae_log2'] for n in names),
            direction_correct_0p1=sum(scores[n][method]['direction_correct_0p1'] for n in names),
            lower_mae_than_no_change=sum(scores[n][method]['mae_log2'] < scores[n]['no_change']['mae_log2']
                                         for n in names),
            materially_better_than_background=improved, materially_worse_than_background=worsened)
    return dict(n_genes=len(names), n_post_dose_points=(len(MINUTES) - 1) * len(names), methods=methods)


def locked_json(filename):
    contents = (ROOT / filename).read_bytes()
    if sha256(contents).hexdigest() != PINS[filename]:
        raise ValueError('Changed panel input: ' + filename)
    return json.loads(contents)


def panel_trajectory(sbml, genes):
    from vhcell.signaling_sparse import ConcentrationRHS, integrate_sparse

    ligands = {name: 1.56 if name == 'E' else 0. for name in LIGANDS}
    rhs = ConcentrationRHS(sbml, ligands)
    coordinates = select_rna(rhs.species, ','.join(genes))
    seconds = np.asarray(MINUTES) * 60.
    grades = []
    for tolerance in (1.e-7, 1.e-9):
        solved = integrate_sparse(rhs, seconds, relative_tolerance=tolerance, absolute_tolerance=1.e-12,
                                  jacobian_mode='fixed')
        if (not solved['success'] or not solved['all_finite']
                or not np.array_equal(solved['trajectory'][:, 0], seconds)):
            raise ValueError('Incomplete integrated RNA panel')
        grades.append(rna_trace(solved['trajectory'][:, 1:].T, coordinates, absolute_tolerance=1.e-12))
    differences = []
    for name in genes:
        coarse, tight = [trace[name]['own_initial_fold'] for trace in grades]
        if coarse is None and tight is None:
            continue
        if coarse is None or tight is None or min(coarse) <= 0 or min(tight) <= 0:
            raise ValueError('Undefined fold at one precision: '+name)
        differences.append(float(np.max(abs(np.log2(np.asarray(coarse) / tight)))))
    discrepancy = max(differences)
    if discrepancy > .001:
        raise ValueError('Panel precision difference exceeds 0.001 log2')
    return grades[1], dict(sbml_sha256=sha256(sbml.encode()).hexdigest(), floating_states=len(rhs.species),
                           maximum_precision_difference_log2=discrepancy)


def main():
    from vhcell.dusp6_feedback import build_feedback_sbml
    from vhcell.dusp6_memory import Dusp6Memory
    from vhcell.fos_refractory import FosRefractory, build_fos_sbml
    from vhcell.myc_transcription import apply_myc_gain_sbml

    observed = locked_json('results/gse69822_regulated_rna_score.json')
    archive = locked_json('results/gse69822_regulated_rna_forecasts.json')
    myc = locked_json('results/myc_transcription_gain_fit.json')
    fos = locked_json('results/fos_refractory_gse69822_fit.json')
    memory = locked_json('results/dusp6_memory_candidate.json')
    genes = list(observed['genes'])
    if (len(genes) != len(set(genes)) or len(genes) != 24 or observed['minutes'] != MINUTES
            or archive['minutes'] != MINUTES or set(genes) != {row['gene'] for row in archive['genes']}):
        raise ValueError('Changed panel identities or time grid')
    source = (ROOT / 'data/sparced/jupyter_notebooks/SPARCEDo4a_v1.xml').read_text()
    parent = build_feedback_sbml(source, Dusp6Memory(**memory['parameters']))
    fos_sbml = build_fos_sbml(parent, FosRefractory(**fos['parameters']))
    models = {'background': parent, 'myc_only': apply_myc_gain_sbml(parent, myc['gain_fraction']),
              'fos_only': fos_sbml, 'combined': apply_myc_gain_sbml(fos_sbml, myc['gain_fraction'])}
    expected = {'background': archive['variant_sha256'], 'myc_only': myc['variant_sha256'],
                'fos_only': fos['fitted_sbml_sha256']}
    diagnostics, traces = {}, {}
    for label, sbml in models.items():
        if label in expected and sha256(sbml.encode()).hexdigest() != expected[label]:
            raise ValueError('Changed locked submodel: '+label)
        traces[label], diagnostics[label] = panel_trajectory(sbml, genes)
        print('Completed panel', label, flush=True)

    # The original forecast is an independent implementation checkpoint for all
    # scoreable coordinates. Keep true zero baselines as concentration trajectories.
    rows, scores = {}, {}
    archived_rows = {r['gene']: r for r in archive['genes']}
    for name in genes:
        assay = observed['genes'][name]
        projected = {label: trace[name]['own_initial_fold'] for label, trace in traces.items()}
        frozen = archived_rows[name]['revised_fold']
        rows[name] = dict(observed_fold=assay['fold'], compartment=assay['compartment'], forecast_fold=projected)
        if any(fold is None for fold in projected.values()):
            if (name != 'ERBB4' or frozen is not None
                    or not all(fold is None for fold in projected.values())):
                raise ValueError('Changed zero-baseline coverage')
            rows[name]['unscored_reason'] = 'Native initial RNA is zero in all four variants'
            rows[name]['predicted_nM'] = {label: trace[name]['nM'] for label, trace in traces.items()}
            continue
        if frozen is None or not np.allclose(frozen, projected['background'], rtol=1.e-6, atol=1.e-9):
            raise ValueError('Archived background forecast mismatch: '+name)
        scores[name] = gene_metrics(assay['fold'], projected)
        rows[name]['scores'] = scores[name]
    other = [name for name in scores if name not in KNOWN_MODULES]
    cyclins = ['CCND1', 'CCND2', 'CCND3']
    if len(scores) != 23 or len(other) != 20:
        raise ValueError('Unexpected scoreable panel size')
    report = dict(series='GSE69822', minutes=MINUTES, dose_nM=1.56, ligand='EGF',
                  normalization='Own initial RNA fold within each gene and model; all five post-dose points scored',
                  input_sha256=PINS, variants=diagnostics, gene_count=len(genes), scoreable_genes=len(scores),
                  material_mae_difference_log2=MATERIAL_DELTA, genes=rows,
                  summaries={key:summarize_group(scores, names) for key, names in
                             [('all', list(scores)), ('excluding_DUSP6_FOS_MYC', other), ('cyclins', cyclins),
                              ('excluding_DUSP6_FOS_MYC_and_cyclins', [g for g in other if g not in cyclins])]})
    (ROOT / 'results/gse69822_regulated_rna_module_impact.json').write_text(
        json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
