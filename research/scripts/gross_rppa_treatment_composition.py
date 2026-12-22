"""Join deposited RPPA specimens to Gross Data 23 and compare doses to the article."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import pandas as pd

FILES = {
    'gross_7.xlsx': 'b35d62e0c687f091124a2c90517c29128ca669534190712d72b464bfefa764ab',
    'gross_25.xlsx': '0f74f51269c94dd8bde300ddfbcd20c1195672fc1be380efbd16d93351196814',
    'PMC9546880.xml': '75075e84aeb295b67cfc8729a8fe21349570b7a85e5986cf35d144addc29426d',
}


def composition(folder):
    for name, expected in FILES.items():
        if sha256((folder / name).read_bytes()).hexdigest() != expected:
            raise ValueError('Source identity changed: ' + name)
    tree = ET.parse(folder / 'PMC9546880.xml')
    section, = [s for s in tree.findall('.//sec') if s.findtext('title') == 'Cell culture methods']
    method = ' '.join(' '.join(section.itertext()).split())
    treatments = method.split('ligand in fresh EM media as follows:')[1].split('The addition of ligand')[0]
    paper = {}
    targets = {'236-EG': 'EGF', '294-HG': 'HGF', '8475-OM': 'OSM',
               '355-BM': 'BMP2', '258-IF': 'IFNG', '240-B': 'TGFB'}
    for dose, catalogue, co_dose in re.findall(
            r'(\d+) ng/ml [^ ,]+ \(R&D Systems #([^)]*)\)(?: \+ (\d+) ng/ml EGF)?', treatments):
        paper[targets[catalogue]] = dict(first_ng_mL=int(dose), second_ligand='EGF' if co_dose else None,
                                         second_ng_mL=int(co_dose or 0))
    if set(paper) != set(targets.values()):
        raise ValueError('Unrecognized article treatment wording')
    matrix = pd.read_excel(folder / 'gross_7.xlsx', sheet_name='MDD_RPPA_Level3', nrows=0)
    identifiers = matrix.columns.drop('antibody')
    metadata = pd.read_excel(folder / 'gross_25.xlsx', sheet_name='MDD_sample_annotations',
                             keep_default_na=False).set_index('specimenID', verify_integrity=True)
    rows = metadata.loc[identifiers]
    if not (len(rows) == 108 and identifiers.is_unique and rows.collection.eq('C1').all()
            and rows.RPPA_QCpass.eq(True).all() and rows.RPPA_Data_Level3.eq('syn12555331').all()
            and rows.ligandDoseUnit.eq('ng/ml').all() and rows.secondLigandDoseUnit.eq('ng/ml').all()
            and rows.timePointUnit.eq('h').all()):
        raise ValueError('Unexpected RPPA specimens, units or collection')
    conditions = {}
    for ligand, samples in rows.groupby('ligand'):
        distinct = samples[['ligandDose', 'secondLigand', 'secondLigandDose']].drop_duplicates()
        if len(distinct) != 1:
            raise ValueError('Concentration varies across specimens in ' + ligand)
        first, second, co_dose = distinct.iloc[0]
        by_hour = {}
        for hour, group in samples.groupby('experimentalTimePoint'):
            if sorted(group.replicate) != ['A', 'B', 'C']:
                raise ValueError('Expected triplicates in every condition and hour')
            by_hour[int(hour)] = dict(zip(group.replicate, group.index))
        expected_times = {0} if ligand == 'ctrl' else {1, 4, 8, 24, 48}
        if set(by_hour) != expected_times:
            raise ValueError('Unexpected times for ' + ligand)
        measured = dict(first_ng_mL=int(first), second_ligand=None if second == 'none' else second,
                        second_ng_mL=int(co_dose))
        conditions[ligand] = dict(metadata=measured, paper=paper.get(ligand), specimens=len(samples),
                                  specimen_ids_by_hour_and_replicate=by_hour)
    return dict(specimens=len(rows), collection='C1', normalized_RPPA_release='syn12555331',
                sources_sha256=FILES, conditions=conditions,
                conflict='Co-EGF is 20 ng/mL in Data 23 and 10 ng/mL in Methods for BMP2, IFNG and TGFB.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source_folder', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(composition(args.source_folder), indent=2, allow_nan=False) + '\n')
