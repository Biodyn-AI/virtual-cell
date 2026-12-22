"""Freeze study 605 predictions with one research program as the only RNA source."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from vhcell.systems_modules import METHODS, predict
from vhcell.systems_regulation import consensus_edges


ROOT = Path(__file__).resolve().parents[1]
PLAN = 'docs/systems_modules_plan.md'
CODE = [PLAN, 'scripts/systems_modules_issue.py', 'src/vhcell/systems_modules.py',
        'src/vhcell/systems_regulation.py', 'tests/test_systems_modules.py']
PLAN_PIN = '3c999406288eaf2c2f92c57a4af6f53ec221898723789358e850114d66a19fc6'
EVIDENCE_PIN = '34ef76228c7c83e85f096035f4efb77067bd52a1d47d6cec2dde20134bdd0dc7'
ISSUE594 = 'ad6cf3144c75ec3ae899c102ecf7654a318fcce2c24c7b737813756d1366bdd3'
RNA596 = '00c11f0bd8bb83ad960d0a38616e409b8670a643ce4c7987ba3712071647d772'
LAB = {'GSE33538': 'Weizmann', 'GSE53405': 'Weizmann', 'GSE69822': 'Kiselev'}


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def graph_inputs(prior):
    metadata = prior/'issued'/'issued.json'
    if digest(metadata) != ISSUE594:
        raise ValueError('Different study 594 inventory')
    expected = json.loads(metadata.read_text())['sources']
    keys = ('hgnc_complete_set.txt', 'signaling.tsv', 'collectri.tsv')
    inputs = {k: digest(prior/'sources'/k) for k in keys}
    if any(v != expected[k] for k, v in inputs.items()):
        raise ValueError('Unverified biological evidence')
    with (prior/'sources'/keys[0]).open() as stream:
        symbols = {row['symbol'] for row in csv.DictReader(stream, delimiter='\t')
                   if row['status'] == 'Approved' and row['locus_group'] == 'protein-coding gene'}
    layers = []
    for k in keys[1:]:
        with (prior/'sources'/k).open() as stream:
            layers.append(consensus_edges(csv.DictReader(stream, delimiter='\t'), symbols,
                                          k == 'collectri.tsv'))
    return SimpleNamespace(signaling=layers[0], transcription=layers[1]), inputs


def source_training(sources, design, hashes, receiver, genes):
    """Choose the complete source program before opening any response file."""
    if receiver not in LAB.values() or {s: r['lab'] for s, r in design.items()} != LAB:
        raise ValueError('Program roster mismatch')
    train = sorted(k for k in LAB if LAB[k] != receiver)
    held = sorted(set(LAB)-set(train))
    training = []
    for k in train:
        path = 'score_only/'+k+'.npz'
        if digest(sources/path) != hashes[path]:
            raise ValueError('Unverified source measurement')
        with np.load(sources/path, allow_pickle=False) as archive:
            labels, times, curves = archive['genes'], archive['minutes'], archive['log2fc']
            np.testing.assert_array_equal(labels, design[k]['genes'])
            np.testing.assert_array_equal(times, design[k]['minutes'])
            if 'valid' in archive:
                np.testing.assert_array_equal(archive['valid'], np.isfinite(curves))
            index = {name: i for i, name in enumerate(labels)}
            if len(index) != len(labels) or curves.shape != (len(labels), len(times)):
                raise ValueError('Invalid source axes')
            training.append((np.asarray(genes), times, curves[[index[g] for g in genes]]))
    return train, held, training


def issue(folder, prior, sources, receiver):
    versions = {k: digest(ROOT/k) for k in CODE}
    if versions[PLAN] != PLAN_PIN or versions['src/vhcell/systems_regulation.py'] != EVIDENCE_PIN:
        raise ValueError('Changed plan or evidence compiler')
    manifest = sources/'SHA256SUMS'
    if digest(manifest) != RNA596:
        raise ValueError('Different source series')
    hashes = {path: h for h, path in (line.split('  ', 1) for line in manifest.read_text().splitlines())}
    if digest(sources/'design.json') != hashes['design.json']:
        raise ValueError('Different experimental design')
    design = json.loads((sources/'design.json').read_text())
    evidence, inputs = graph_inputs(prior)
    targets = {b for a, b in evidence.transcription}
    genes = sorted(targets.intersection(*(r['genes'] for r in design.values())))
    if len(targets) != 6486 or len(genes) != 5618:
        raise ValueError('Different 600 target panel')
    train, held, training = source_training(sources, design, hashes, receiver, genes)
    minutes = np.unique(np.concatenate([design[k]['minutes'] for k in held]))
    checks = {}
    values = predict(evidence, training, genes, minutes, checks=checks)
    if tuple(values) != METHODS or any(digest(ROOT/k) != h for k, h in versions.items()):
        raise ArithmeticError('Changed models or code')
    out = folder/receiver
    out.mkdir(exist_ok=False)
    outputs = {}
    for series in held:
        columns = np.searchsorted(minutes, design[series]['minutes'])
        np.testing.assert_array_equal(minutes[columns], design[series]['minutes'])
        predictions = np.stack([v[:, columns] for v in values.values()])
        path = out/(series+'.npz')
        with path.open('xb') as stream:
            np.savez(stream, genes=genes, minutes=minutes[columns], names=METHODS,
                     predictions=predictions)
        with np.load(path, allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved['predictions'], predictions)
            np.testing.assert_array_equal(saved['genes'], genes)
            np.testing.assert_array_equal(saved['minutes'], design[series]['minutes'])
            np.testing.assert_array_equal(saved['names'], METHODS)
        outputs[series] = digest(path)
    report = dict(receiver=receiver, sources=train, design=hashes['design.json'], input=RNA596,
                  code=versions, held=held, upstream=ISSUE594, models=METHODS,
                  numerical=checks, outputs=outputs, evidence=inputs,
                  training_sha256={k: hashes['score_only/'+k+'.npz'] for k in train})
    path = out/'issued.json'
    with path.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(receiver, len(genes), len(values), checks, digest(path), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('folder', 'prior', 'sources'):
        parser.add_argument(key, type=Path)
    parser.add_argument('receiver', choices=('Kiselev', 'Weizmann'))
    issue(**vars(parser.parse_args()))
