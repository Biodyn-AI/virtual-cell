"""Compare the native nuclear MYC pool and degradation semantics against published measurements."""
import csv
from hashlib import sha256
import io
import json
from math import log
from pathlib import Path
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
SOURCE = ROOT / 'data/sparced/jupyter_notebooks/SPARCEDo4a_v1.xml'
SOURCE_SHA = 'b06c0bf5b36af735607a6841de0bd7cfd7a9767380d0d6fed31f33aa2ef8ef6c'
TABLE_DIR = Path.home() / '.cache/vhcell-mcf10a-processed-sources-v1'
TABLES = {
    'wellcomeopenres-3-15665-s0005.tgz': '46295b02efc65eef37a53064ea870d6cbb156fede90a3b20d87b5b9c1dfeac76',
    'wellcomeopenres-3-15665-s0006.tgz': '2460a68ceac8b96605c6a6adb008d95e95aa2342d9aa00421b684673d0b4cf85',
}
AVOGADRO = 6.02214076e23


def protein_balance(*, protein_nM, cytoplasm_L, nucleus_L, birth_cytoplasm_nM_per_s, loss_coefficient_per_s):
    """Both native amount fluxes use cytoplasmic volume; the receiving pool is nuclear."""
    effective = loss_coefficient_per_s * cytoplasm_L / nucleus_L
    copies = protein_nM * 1.e-9 * nucleus_L * AVOGADRO
    production = birth_cytoplasm_nM_per_s * 1.e-9 * cytoplasm_L * AVOGADRO
    return dict(effective_loss_per_s=effective, half_life_min=log(2.) / (effective * 60.), initial_copies=copies,
                production_copies_per_s=production, degradation_copies_per_s=copies * effective,
                fixed_input_equilibrium_nM=birth_cytoplasm_nM_per_s / loss_coefficient_per_s,
                fixed_input_equilibrium_copies=production / effective)


def ly_measurements():
    rows = []
    for archive, expected in TABLES.items():
        contents = (TABLE_DIR / archive).read_bytes()
        if sha256(contents).hexdigest() != expected:
            raise ValueError('Changed Ly et al. supplement: '+archive)
        with tarfile.open(fileobj=io.BytesIO(contents), mode='r:gz') as package:
            member, = package.getmembers()
            with package.extractfile(member) as stream:
                delimiter = ',' if member.name.endswith('.csv') else '\t'
                table = csv.reader(io.TextIOWrapper(stream, encoding='utf-8'), delimiter=delimiter)
                columns = next(table)
                accession_column = columns.index('accession' if delimiter == ',' else 'Protein')
                gene_column = columns.index('gene' if delimiter == ',' else 'Gene')
                matched, = [r for r in table if r[accession_column] == 'P01106' and r[gene_column] == 'MYC']
                rows.append((columns, matched))
    copy_row = dict(zip(*rows[0], strict=True))
    header, half_row = rows[1]
    # The published basal table has two blocks with the same column names.
    # Keep both fit diagnostics and the missing sentinels visible.
    starts = [i for i, name in enumerate(header) if name == 'id']
    if len(starts) != 2 or header[starts[0]:starts[1]] != header[starts[1]:]:
        raise ValueError('Unexpected basal pulse-SILAC table schema')
    blocks = []
    for start in starts:
        block = dict(zip(header[starts[1]:], half_row[start:start+len(header[starts[1]:])], strict=True))
        blocks.append({key: float(block[key]) for key in ('turn', 'half', 'half_err', 'tau_err', 'R2')})
    return dict(accession=copy_row['accession'], copies_per_cell=int(copy_row['cn']),
                peptides=int(copy_row['peptides']), coverage_percent=float(copy_row['sequence coverage']),
                unique_peptides_reported=copy_row['unique peptides'], basal_turnover_fit_blocks=blocks)


def main():
    import libsbml
    import numpy as np
    from vhcell.dusp6_feedback import build_feedback_sbml
    from vhcell.dusp6_memory import Dusp6Memory
    from vhcell.fos_refractory import FosRefractory, build_fos_sbml
    from vhcell.myc_transcription import apply_myc_gain_sbml
    from vhcell.signaling import LIGANDS
    from vhcell.signaling_sparse import ConcentrationRHS, integrate_sparse

    source = SOURCE.read_text()
    if sha256(source.encode()).hexdigest() != SOURCE_SHA:
        raise ValueError('Unexpected SPARCED source')
    inputs = ROOT / 'data/sparced/input_files'
    with (inputs / 'Observables.txt').open() as stream:
        observable = {r['']: float(r['Myc']) for r in csv.DictReader(stream, delimiter='\t') if float(r['Myc'])}
    with (inputs / 'OmicsData.txt').open() as stream:
        omics, = [r for r in csv.DictReader(stream, delimiter='\t') if r['gene'] == 'MYC']
    if observable != {'cMyc': 1.}:
        raise ValueError('Expected one native MYC protein pool')
    def settings(filename):
        return json.loads((ROOT / 'results' / filename).read_text())
    parent = build_feedback_sbml(source, Dusp6Memory(**settings('dusp6_memory_candidate.json')['parameters']))
    fos = build_fos_sbml(parent, FosRefractory(**settings('fos_refractory_gse69822_fit.json')['parameters']))
    combined = apply_myc_gain_sbml(fos, settings('myc_transcription_gain_fit.json')['gain_fraction'])
    combined_sha = sha256(combined.encode()).hexdigest()
    if combined_sha != settings('gse69822_regulated_rna_module_impact.json')['variants']['combined']['sbml_sha256']:
        raise ValueError('Changed combined model')
    document = libsbml.readSBMLFromString(combined)
    model = document.getModel()
    laws = {name:libsbml.formulaToL3String(model.getReaction(name).getKineticLaw().getMath())
            for name in ('vTL100', 'vTLCd83')}
    if laws != {'vTL100':'k102_1 * m_MYC * (EIF4E / (k102_2 + EIF4E)) * Cytoplasm',
                'vTLCd83':'k226 * cMyc * Cytoplasm'} or model.getSpecies('cMyc').getCompartment() != 'Nucleus':
        raise ValueError('Unexpected MYC amount rates or compartment')
    species = {name:model.getSpecies(name).getInitialConcentration() for name in ('cMyc', 'm_MYC', 'EIF4E')}
    rates = {name:model.getParameter(name).getValue() for name in ('k102_1', 'k102_2', 'k226')}
    volumes = {name:model.getCompartment(name).getSize() for name in ('Cytoplasm', 'Nucleus')}
    birth = rates['k102_1'] * species['m_MYC'] * species['EIF4E'] / (rates['k102_2'] + species['EIF4E'])
    balance = protein_balance(protein_nM=species['cMyc'], cytoplasm_L=volumes['Cytoplasm'],
                              nucleus_L=volumes['Nucleus'], birth_cytoplasm_nM_per_s=birth,
                              loss_coefficient_per_s=rates['k226'])

    # The radioactive chase follows an old, labeled cohort while unlabeled MYC
    # can still be synthesized. Native MYC loss is linear and independent of
    # other states. Turning off the MYC source makes cMyc an exact tracer for
    # this endpoint only; other chase-state trajectories are not interpreted.
    rhs = ConcentrationRHS(combined, {name:0. for name in LIGANDS})
    state_index = rhs.species.index('cMyc')
    native_derivative = rhs(0., rhs.initial_state)[state_index]
    net = (balance['production_copies_per_s'] - balance['degradation_copies_per_s']) / (volumes['Nucleus'] * 1.e-9 * AVOGADRO)
    if not np.isclose(native_derivative, net, rtol=1.e-8, atol=1.e-12):
        raise ValueError('Initial model derivative differs from native net production')
    rhs.roadrunner['k102_1'] = 0.
    minutes = np.array([0, 10, 20, 30, 40, 70])
    seconds = minutes * 60.
    solved = integrate_sparse(rhs, seconds, relative_tolerance=1.e-9, absolute_tolerance=1.e-12, jacobian_mode='fixed')
    if not solved['success'] or not solved['all_finite'] or not np.array_equal(solved['trajectory'][:,0], seconds):
        raise ValueError('Full-network MYC chase failed')
    protein = solved['trajectory'][:, state_index + 1]
    relative = protein / protein[0]
    expected = np.exp(-seconds * balance['effective_loss_per_s'])
    discrepancy = float(np.max(abs(relative - expected)))
    if discrepancy > 1.e-7:
        raise ValueError('Computational chase differs from exact first-order loss')
    ly = ly_measurements()
    report = dict(source_sha256=SOURCE_SHA, combined_sbml_sha256=combined_sha, floating_states=len(rhs.species),
                  table_sha256=TABLES, observable=observable, source_reaction_laws=laws, source_parameters=rates,
                  source_volumes_L=volumes, source_initial_nM=species,
                  input_protein_copies=float(omics['Exp Protein']), input_literature_half_life_h=float(omics['Protein_half_life_lit_h']),
                  input_schwan_half_life_h=float(omics['Protein_half_life_Schwan_h']), balance=balance,
                  chase=dict(minutes=minutes.tolist(), fold=relative.tolist(), max_absolute_fold_error_vs_analytic=discrepancy),
                  endogenous_control=dict(study='Arnold et al., EMBO J 2009, Fig. 7D',
                                          doi='10.1038/emboj.2008.279', assay='35S-methionine pulse chase of endogenous immunoprecipitated c-Myc',
                                          half_life_min=20.,
                                          model_over_measured_half_life=balance['half_life_min'] / 20.),
                  ly_engineered_unactivated=dict(**ly, model_over_measured_copies=balance['initial_copies']/ly['copies_per_cell']))
    (ROOT / 'results/myc_protein_turnover_audit.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
