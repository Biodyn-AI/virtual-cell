"""Execute the two published no-inhibitor PEtab cell contexts at deposited estimates."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile

import libsbml
import numpy as np
import roadrunner

from competitive_erbb_imoto import MINUTES


ZIP_SHA = '0152a8139b398d4a1ae23e321e455b5d788d5dace5b665a834ef44dda723019d'


def member(archive, prefix):
    name, = [n for n in archive.namelist() if '/' + prefix in n]
    return archive.read(name).decode()


def setup(xml, estimates, condition):
    values = dict(estimates)
    for model_id, value in condition.items():
        if model_id not in ('conditionName', 'conditionId'):
            values[model_id] = estimates[value] if value in estimates else float(value)
    doc = libsbml.readSBMLFromString(xml)
    model = doc.getModel()
    # The PEtab deposit references extra symbols in MathML. Bind these from
    # the condition and parameter tables before passing the SBML to RoadRunner.
    for identifier, value in values.items():
        parameter = model.getParameter(identifier)
        species = model.getSpecies(identifier)
        if species:
            species.setInitialAmount(value)
        elif parameter:
            parameter.setValue(value)
        elif model.getElementBySId(identifier) is None:
            parameter = model.createParameter()
            parameter.setId(identifier)
            parameter.setValue(value)
            parameter.setConstant(True)
    return libsbml.writeSBMLToString(doc)


def run(archive_path):
    if hashlib.sha256(archive_path.read_bytes()).hexdigest() != ZIP_SHA:
        raise ValueError('PEtab release differs from BioModels checksum')
    with zipfile.ZipFile(archive_path) as archive:
        estimates = {r['parameterId']: float(r['nominalValue']) for r in
                     csv.DictReader(io.StringIO(member(archive, 'parameters_')), delimiter='\t')}
        conditions = list(csv.DictReader(io.StringIO(member(archive, 'experimentalCondition_')), delimiter='\t'))
        xml = member(archive, 'model_')
    record = {}
    for line in ('MCF7', 'T47D'):
        record[line] = {}
        for ligand in ('EGF', 'HRG'):
            name = 'no_inhibitor_' + line + '_' + ligand
            condition, = [r for r in conditions if r['conditionId'] == name]
            rr = roadrunner.RoadRunner(setup(xml, estimates, condition))
            rr.integrator.relative_tolerance = 1e-8
            rr.integrator.absolute_tolerance = 1e-10
            rr.integrator.maximum_num_steps = 200000
            clocks = [0, 59.99, *[60 + m for m in MINUTES]]
            values = np.asarray(rr.simulate(times=clocks, selections=['time', 'ligand', 'pERK', 'ppERK', 'pAKT']))
            if np.any(values[:2, 1] != 0) or not np.all(values[3:, 1] == 1) or not np.isfinite(values).all():
                raise ValueError('Released ligand event or integration failed')
            record[line][ligand] = dict(ERK=(values[2:, 2] + values[2:, 3]).tolist(), AKT=values[2:, 4].tolist(),
                                        ligand_event=values[:, 1].tolist())
    return dict(minutes=MINUTES, archive_sha256=ZIP_SHA, lines=record, concentration='binary ligand stimulus')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.archive), sort_keys=True, allow_nan=False))
