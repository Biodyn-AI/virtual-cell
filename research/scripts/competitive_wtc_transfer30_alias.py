"""Rescore the six sealed WTC11 measurements after removing the previous-symbol target BEX3."""

import argparse
from pathlib import Path

import numpy as np

from competitive_crispri import dump, load
from competitive_median import file_hash
from competitive_turin import indices

GENE = 'BEX3'
GUIDE = 'NGFRAP1'
ENSEMBL = 'ENSG00000166681'


def masked_error(truth, prediction, genes, before):
    if genes.count(GENE) != 1:
        raise ValueError('The excluded RNA must occur exactly once')
    keep = np.array(genes) != GENE
    absolute = np.abs(truth - prediction)
    if not np.allclose(absolute.mean(1), before, rtol=0, atol=2e-13):
        raise ValueError('Input axes or estimates differ from the original score')
    removed = absolute[:, ~keep].ravel()
    after = absolute[:, keep].mean(axis=1)
    np.testing.assert_allclose(
        after, (np.array(before) * len(genes) - removed) / (len(genes) - 1), rtol=0, atol=2e-13
    )
    return after, removed


def audit(archive, hgnc, plan, out):
    import h5py

    source_record = load(hgnc)['response']['docs']
    if len(source_record) != 1:
        raise ValueError('Expected one HGNC previous-symbol record')
    r = source_record[0]
    if (r['symbol'], r['ensembl_gene_id'], r['hgnc_id']) != (
        GENE,
        ENSEMBL,
        'HGNC:13388',
    ) or GUIDE not in r['prev_symbol']:
        raise ValueError('HGNC identity differs from the registered map')
    identity = {}
    for state, path in [
        ('pilot', archive / 'raw/IGVFFI7586HWIH.h5'),
        ('cm', archive / 'state-inputs/cm.h5'),
        ('npc', archive / 'state-inputs/npc.h5'),
    ]:
        with h5py.File(path) as h:
            f = h['matrix/features']
            names = f['name'].asstr()[:]
            ids = f['id'].asstr()[:]
            gex = f['feature_type'].asstr()[:] == 'Gene Expression'
            rows = np.flatnonzero(gex & ((names == GENE) | (names == GUIDE) | (ids == ENSEMBL)))
            if [(names[i], ids[i]) for i in rows] != [(GENE, ENSEMBL)]:
                raise ValueError('Unexpected target RNA features')
        identity[state] = dict(row=int(rows[0]), name=GENE, ensembl=ENSEMBL)
    with np.load(archive / 'state-inputs/frozen.npz') as prior:
        original_targets = prior['targets'].tolist()
        panel = prior['genes'].tolist()
        if (
            len(original_targets) != 58
            or set(panel) & set(original_targets)
            or GENE not in panel
            or GUIDE in original_targets
            or GENE in original_targets
        ):
            raise ValueError('Unexpected original source roster or GEX panel')
    source_state_genes = {}
    for k in ('pilot', 'cm', 'npc'):
        measured = (
            archive / 'pilot/observed.npz'
            if k == 'pilot'
            else archive / 'state-inputs' / k / 'observed.npz'
        )
        with np.load(measured) as z:
            source_state_genes[k] = len(set(panel) & set(z['genes'].tolist()))
    archives = archive / 'workspace/results'
    pre = load(archives / 'competitive_wtc_transfer30_reserved_preoutcome.json')
    corrected = {}
    for phase in ('reserved', 'reserved-native'):
        path = archive / 'held' / phase
        if file_hash(path / 'pre-outcome.json.gz') != pre['seals'][phase]:
            raise ValueError('Altered physical pre-outcome seal')
        seal = load(path / 'pre-outcome.json.gz')['files']
        corrected[phase] = {}
        for state in identity:
            orig_path = archives / f'competitive_wtc_transfer30_{phase}_{state}_scores.json.gz'
            original = load(orig_path)
            base = path / state
            if file_hash(base / 'observed.npz') != original['observed_sha256']:
                raise ValueError('Changed original RNA')
            for name in ('forecasts.npz', 'separate.npz'):
                if file_hash(base / name) != seal[state + '/' + name]:
                    raise ValueError('Changed sealed forecast')
            with (
                np.load(base / 'forecasts.npz') as pooled,
                np.load(base / 'separate.npz') as separate,
                np.load(base / 'observed.npz') as obs,
            ):
                genes = pooled['genes'].tolist()
                ts = pooled['targets'].tolist()
                if (
                    genes != separate['genes'].tolist()
                    or ts != separate['targets'].tolist()
                    or ts != original['targets']
                    or GUIDE not in ts
                ):
                    raise ValueError('Changed identity or gene axes')
                y = obs['h1_depth'][
                    np.ix_(indices(obs['targets'].tolist(), ts), indices(obs['genes'].tolist(), genes))
                ]
                errors, removed, deltas = {}, {}, {}
                for m, sc in original['methods'].items():
                    if m == 'zero':
                        pred = np.zeros_like(y)
                    else:
                        source, key = m.split('_', 1)
                        pred = (pooled if source == 'pooled' else separate)[key]
                    before = np.array([sc['per_target_mae'][t] for t in ts])
                    errors[m], removed[m] = masked_error(y, pred, genes, before)
                    deltas[m] = float(abs(errors[m] - before).max())
                draws = np.random.default_rng(77432).integers(len(ts), size=(20000, len(ts)))
                main = errors['pooled_resampled']
                methods = {}
                for name, e in errors.items():
                    diff = e - main
                    methods[name] = dict(
                        mae=float(e.mean()),
                        gain=float(diff.mean()),
                        ci95=np.quantile(diff[draws].mean(1), [0.025, 0.975]).tolist(),
                        wins=int((diff > 0).sum()),
                        ties=int((diff == 0).sum()),
                        per_target_mae=dict(zip(ts, e.tolist())),
                        excluded_feature_mae=float(removed[name].mean()),
                        largest_target_mae_shift=deltas[name],
                    )
                best = min(
                    (m for m in methods if m != 'pooled_resampled'), key=lambda m: methods[m]['mae']
                )
                corrected[phase][state] = dict(
                    genes=len(genes) - 1,
                    registered_genes=len(genes),
                    targets=ts,
                    strongest=best,
                    methods=methods,
                    positive_lower_vs_all=all(
                        v['ci95'][0] > 0 for m, v in methods.items() if m != 'pooled_resampled'
                    ),
                    original_score_sha256=file_hash(orig_path),
                    forecast_sha256=original['forecast_sha256'],
                )
    dump(
        out,
        dict(
            guide=GUIDE,
            current_symbol=GENE,
            ensembl=ENSEMBL,
            hgnc='HGNC:13388',
            hgnc_sha256=file_hash(hgnc),
            raw_features=identity,
            registration_sha256=file_hash(plan),
            source_roster=dict(
                targets=58,
                genes=len(panel),
                scored_state_genes=source_state_genes,
                NGFRAP1_target=False,
                BEX3_target=False,
                BEX3_readout=True,
                own_target_columns=0,
            ),
            panels=corrected,
        ),
    )


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ('archive', 'hgnc', 'plan', 'out'):
        cli.add_argument(field, type=Path)
    audit(**vars(cli.parse_args()))
