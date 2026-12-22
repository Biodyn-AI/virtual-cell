"""Compare starved MCF10A targeted proteomics with the frozen native DUSP6 pool."""
from decimal import Decimal
import hashlib
import io
import json
from pathlib import Path
import urllib.request
import xml.etree.ElementTree as ET
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
TABLE_URL = ('https://ftp.ebi.ac.uk/pub/databases/biostudies/S-EPMC/860/S-EPMC5036860/'
             'Files/NIHMS816226-supplement-Supplemental_Tables.zip')
PEPTIDE = 'DSTNLDVLEEFGIK'
LABELS = {'M3':'MCF10A','M5':'Ratio','N5':'CV','O5':'Cell_copy_number',
          'A10':'DUSP6','B10':PEPTIDE,'C10':'PRISM'}
FORMS = ['MKP3','pERK_MKP3','ppERK_MKP3']


def digest(body):
    return hashlib.sha256(body).hexdigest()


def fetch(url, limit):
    with urllib.request.urlopen(url, timeout=10) as response:
        body = response.read(limit+1)
    if len(body) > limit:
        raise ValueError('response exceeds the registered size')
    return body


def observed_copies(cells):
    if any(cells.get(key) != value for key,value in LABELS.items()):
        raise ValueError('unexpected identity or headers in Table S5')
    count = Decimal(cells['O10'])
    if not count.is_finite() or count <= 0:
        raise ValueError('positive measured copies required')
    return count


def baseline_comparison(pool, observed, avogadro):
    if pool['protein_pool_species'] != FORMS:
        raise ValueError('expected the three audited cytoplasmic protein forms')
    concentration = Decimal(str(pool['initial_protein_pool_nM']))
    volume = Decimal(str(pool['cytoplasm_litre']))
    copies = concentration * Decimal('1e-9') * volume * avogadro
    return {'model_copy_equivalents':str(copies), 'measured_over_model':str(observed/copies),
            'observed_copies_per_cell':str(observed),'model_nM':str(concentration),
            'model_reference_volume_L':str(volume),'model_Avogadro_per_mol':str(avogadro)}


def assay_cells(workbook):
    """Read cached cell values after validating the sheet's workbook relationship."""
    with ZipFile(io.BytesIO(workbook)) as package:
        sheets = ET.fromstring(package.read('xl/workbook.xml')).findall('.//{*}sheet')
        sheet, = [s for s in sheets if s.get('name') == 'Table S5']
        rel_id = sheet.attrib['{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id']
        rels = ET.fromstring(package.read('xl/_rels/workbook.xml.rels'))
        target, = [r.get('Target') for r in rels if r.get('Id') == rel_id]
        if target != 'worksheets/sheet5.xml':
            raise ValueError('unexpected Table S5 worksheet')
        strings = [''.join(n.text or '' for n in entry.iterfind('.//{*}t'))
                   for entry in ET.fromstring(package.read('xl/sharedStrings.xml'))]
        values = {}
        selected = set(LABELS) | {'M10','N10','O10'}
        for cell in ET.fromstring(package.read('xl/'+target)).iterfind('.//{*}c'):
            address = cell.get('r')
            if address in selected:
                value = cell.findtext('{*}v')
                if address in values or value is None:
                    raise ValueError('duplicate or absent cell value')
                values[address] = strings[int(value)] if cell.get('t') == 's' else value
        return values


def main():
    archive = fetch(TABLE_URL,1492965)
    if digest(archive) != '78e00d340e591f03b98927e7740ad26925c0a83074628b11b4024eab82050da0':
        raise ValueError('supplement hash changed')
    with ZipFile(io.BytesIO(archive)) as package:
        workbook = package.read('Supplementary Tables Sci.Signal.aaf0891.xlsx')
    if digest(workbook) != '4b4a07e1a87201ab8830da6edea5b36e1ad333471fa615f30305629659ea64a7':
        raise ValueError('workbook hash changed')
    cells = assay_cells(workbook)
    pool_bytes = (ROOT/'results/dusp6_pool_audit_v1.json').read_bytes()
    if digest(pool_bytes) != 'd849f2efe906324812311dab11a8e53ee1f44bb9ba00fdeaa37634935fde979a':
        raise ValueError('model pool audit hash changed')
    pool = json.loads(pool_bytes)
    quantities = json.loads((ROOT/'results/expression_quantity_audit.json').read_bytes())
    avogadro = Decimal(str(quantities['source_Avogadro']))
    assert pool['passed'] and avogadro == Decimal('6.023e23')
    comparison = baseline_comparison(pool['source'], observed_copies(cells), avogadro)
    assert Decimal(comparison['model_copy_equivalents']) == (
        Decimal(str(pool['conditions']['no_EGF']['protein']['initial_pool_mol'])) * avogadro)
    sequence_reference = json.loads((ROOT/'results/dusp6_reference_encoding.json').read_bytes())['protein']
    isoforms = {}
    for accession, seal in [('Q16828-1', sequence_reference['sequence_sha256']),
                            ('Q16828-2','4ce5fac898c82ab1addc9ff90f9cd52e3aa797f01fe4980fffad408e6d9e19c0')]:
        fasta = fetch('https://rest.uniprot.org/uniprotkb/'+accession+'.fasta',4096).decode('ascii')
        header, *lines = fasta.splitlines()
        sequence = ''.join(lines)
        if not header.startswith('>') or digest(sequence.encode()) != seal:
            raise ValueError('isoform sequence changed')
        sites = [i+1 for i in range(len(sequence)) if sequence.startswith(PEPTIDE,i)]
        isoforms[accession] = {'length':len(sequence),'sequence_sha256':seal,'peptide_starts_one_based':sites}
    print(json.dumps({'schema':'DUSP6_starved_MCF10A_protein_comparison_v1','source':TABLE_URL,
        'archive_sha256':digest(archive),'workbook_sha256':digest(workbook),'Table_S5':cells,
        'pool_audit_sha256':digest(pool_bytes),'forms':FORMS,'isoforms_checked':isoforms,
        'comparison':comparison,'assumption':'Whole-lysate peptide is compared with all modeled copies of the 381-residue reference.',
        'interpretation':'Retrospective cross-study abundance discrepancy. CV is the reported assay statistic. Native initial conditions were preserved.'},indent=2))


if __name__ == '__main__':
    main()
