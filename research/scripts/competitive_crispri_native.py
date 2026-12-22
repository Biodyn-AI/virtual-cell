"""Scale individual native transcription reactions and simulate held RNA responses."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import libsbml
import numpy as np

from fit_erk_rna_response import background, solve
from score_flat90_transfer import RESULTS
from vhcell.erk_rna_response import transcription_map
from vhcell.rna_regulation_profiles import build_research_profile
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import ConcentrationRHS


def configured(xml, genes):
    registered = transcription_map(ET.fromstring(xml), genes)
    document = libsbml.readSBMLFromString(xml)
    model = document.getModel()
    for gene, (birth, _, _) in registered.items():
        parameter = model.createParameter()
        key = 'transcription_retention_' + gene
        parameter.setId(key)
        parameter.setValue(1.)
        parameter.setConstant(True)
        law = model.getReaction(birth).getKineticLaw()
        product = libsbml.ASTNode(libsbml.AST_TIMES)
        product.addChild(libsbml.parseL3Formula(key))
        product.addChild(law.getMath().deepCopy())
        if law.setMath(product) != libsbml.LIBSBML_OPERATION_SUCCESS:
            raise ValueError('Could not multiply transcription reaction for ' + gene)
    return libsbml.writeSBMLToString(document), {gene: v[0] for gene, v in registered.items()}


def targets(archive, roster):
    with (archive / 'library/H1_2025/units.csv').open() as handle:
        h1 = {r['target_symbol'] for r in csv.DictReader(handle)} & roster
    panels = {}
    for partition in ('vcc_validation', 'vcc_final'):
        with (archive / partition / 'pert_counts.csv').open() as handle:
            panel = {r['target_gene'] for r in csv.DictReader(handle)}
            panels[partition] = dict(total=len(panel), supported=sorted(panel & roster))
    return sorted(h1 | set().union(*(v['supported'] for v in panels.values()))), sorted(h1), panels


def run(archive, output, part, parts, roster_path):
    roster = set(json.loads(roster_path.read_text())['rna']['10.0']['E'])
    genes, h1, panels = targets(archive, roster)
    parent, _ = build_research_profile(background(), 'flat90-pol2', RESULTS)
    xml, births = configured(parent, genes)
    cell = ConcentrationRHS(xml, {n: {'E': 1.56, 'INS': 861.}.get(n, 0.) for n in LIGANDS})
    prepared = solve(cell, cell.initial_state, [0, 1440], 1e-8).y[:, -1]
    minutes = [0, 1440, 4320, 7200]
    control = solve(cell, prepared, minutes, 1e-8).y
    indices = {g: cell.species.index('m_' + g) for g in sorted(roster)}
    selected = [g for g, i in indices.items() if control[i].min() > 1e-12]
    ids = [indices[g] for g in selected]
    output.mkdir(parents=True, exist_ok=True)
    for gene in genes[part::parts]:
        cell.roadrunner['transcription_retention_' + gene] = .2
        treated = solve(cell, prepared, minutes, 1e-8).y
        cell.roadrunner['transcription_retention_' + gene] = 1.
        if np.min(treated[ids]) <= 0:
            raise ValueError('Nonpositive expressed transcript for target ' + gene)
        fold = np.log2(treated[ids, 1:] / control[ids, 1:])
        record = dict(target=gene, birth=births[gene], response=dict(zip(selected, fold.tolist())), hours=[24, 72, 120],
                      retention=.2, h1_targets=h1, challenge_panels=panels, parent_sha256=hashlib.sha256(parent.encode()).hexdigest(),
                      modified_sha256=hashlib.sha256(xml.encode()).hexdigest())
        (output / (gene + '.json')).write_text(json.dumps(record, sort_keys=True, allow_nan=False))
        print(gene, len(selected), flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('archive', 'output', 'roster'):
        cli.add_argument(name, type=Path)
    cli.add_argument('--part', type=int, default=0)
    cli.add_argument('--parts', type=int, default=1)
    args = cli.parse_args()
    run(args.archive, args.output, args.part, args.parts, args.roster)
