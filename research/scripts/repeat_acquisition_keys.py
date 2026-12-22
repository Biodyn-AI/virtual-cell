"""Rebuild Chongqing and HCC sample and antigen keys without reading count matrices."""

import gzip
import json
from pathlib import Path
import re

from scripts.repeat_surface_data import BACKBONE, TARGETS


def inventory(sources):
    """Derive GEO URLs independently and require the complete registered roster."""
    root = Path(sources)
    observed = {}
    for study, site, expected in [('GSE279451', 'Chongqing', 40), ('GSE313642', 'HCC', 23)]:
        people = set()
        records = (root/(study+'_gsm.soft')).read_text().split('^SAMPLE = ')[1:]
        for record in records:
            gsm = record.splitlines()[0]
            titles = re.findall(r'^!Sample_title = (.+)$', record, re.M)
            if (not re.fullmatch(r'GSM\d+', gsm) or len(titles) != 1
                    or re.findall(r'^!Sample_geo_accession = (.+)$', record, re.M) != [gsm]
                    or study not in re.findall(r'^!Sample_series_id = (.+)$', record, re.M)):
                raise ValueError('Inconsistent GSM record')
            files = re.findall(r'^!Sample_supplementary_file_\d+ = (.+)$', record, re.M)
            base = f'ftp://ftp.ncbi.nlm.nih.gov/geo/samples/{gsm[:-3]}nnn/{gsm}/suppl/{gsm}_'
            if site == 'Chongqing':
                match = re.fullmatch(r'citeseq ((?:Abd-S|Res-S|Uri-S|HC|IC)\d+)', titles[0])
                if not match:
                    raise ValueError('Unrecognized Chongqing title')
                person = match[1]
                # The S number must also be unique across the three group prefixes.
                key = person.split('-')[-1]
                stem = person+'.'
            else:
                match = re.fullmatch(r'HCC PBMC patient ([AB]-\d{2}) timepoint C1D1 CITE-seq( replicate 1)?', titles[0])
                if not match:
                    continue
                person = key = match[1]
                if re.findall(r'^!Sample_characteristics_ch1 = time: (.+)$', record, re.M) != ['C1D1']:
                    raise ValueError('Inconsistent visit')
                # Visit is specified by the title and time field, not by -01 or -02.
                suffix = '-01_01_FB_' if match[2] else '-0[12]_FB_'
                candidates = [s for s in files if re.fullmatch(re.escape(base+person)+suffix+r'features\.tsv\.gz', s)]
                if len(candidates) != 1:
                    raise ValueError('Wrong HCC participant or replicate')
                stem = candidates[0][len(base):-len('features.tsv.gz')]
            urls = {k: base+stem+k+ext for k, ext in
                    [('barcodes', '.tsv.gz'), ('features', '.tsv.gz'), ('matrix', '.mtx.gz')]}
            if sorted(files) != sorted(urls.values()) or key in people or gsm in observed:
                raise ValueError('Duplicate participant or inconsistent GEO triplet')
            people.add(key)
            observed[gsm] = dict(site=site, person=person,
                                 urls={k: v.replace('ftp:', 'https:') for k, v in urls.items()})
        if len(people) != expected:
            raise ValueError(f'Incomplete {site} cohort')
    if observed != json.loads((root/'roster.json').read_text()):
        raise ValueError('Roster disagrees with source samples')
    return observed


# The same four-digit antibody identifiers are present in both dictionaries.
ANTIGENS = dict(pair.split(':') for pair in (
    '0009:CD275 0023:CD155 0032:CD154 0034:CD3 0046:CD8 0047:CD56 0050:CD19 '
    '0063:CD45RA 0072:CD4 0081:CD14 0085:CD25 0087:CD45RO 0088:CD279 0089:TIGIT '
    '0100:CD20 0143:CD196 0144:CD185 0145:CD103 0146:CD69 0154:CD27 0155:CD107a '
    '0159:HLA-DR 0160:CD1c 0168:CD57 0171:CD278 0368:CD226 0390:CD127').split())
ALIASES = {'CD196': 'CCR6', 'CD185': 'CXCR5', 'CD278': 'ICOS'}
SYNONYMS = {**ALIASES, 'CD275': 'B7-H2, ICOSL', 'CD155': 'PVR', 'CD279': 'PD-1',
            'TIGIT': 'VSTM3', 'CD103': 'Integrin alpha E', 'CD107a': 'LAMP-1',
            'CD226': 'DNAM-1', 'CD127': 'IL-7Ra'}


def markers(path, site):
    """Check antibody identity and display text before returning original row indices."""
    if site not in ('Chongqing', 'HCC'):
        raise ValueError('Unknown assay')
    found = {}
    n = 0
    with gzip.open(path, 'rt') as stream:
        for n, line in enumerate(stream, 1):
            identifier, name, kind = line.rstrip('\n').split('\t')
            if kind != 'Antibody Capture':
                continue
            if site == 'Chongqing':
                code = identifier.removeprefix('C')
                label = name.split('-', 1)[-1]
                valid = identifier == 'C'+code and name == identifier+'-'+label
            else:
                code, label = name.split(' ', 1)[0], identifier
                species = 'human/mouse/rat' if label == 'CD278' else 'human'
                description = f'{code} anti-{species} {label}'
                valid = name == description or (label in SYNONYMS and name == f'{description} ({SYNONYMS[label]})')
            marker = ALIASES.get(label, label)
            if code not in ANTIGENS and marker not in BACKBONE+TARGETS:
                continue
            if not valid or ANTIGENS.get(code) != label or marker in found:
                raise ValueError('Conflicting antibody identifier or name')
            found[marker] = n-1
    if set(found) != set(BACKBONE+TARGETS):
        raise ValueError('Incomplete antibody dictionary')
    return n, [found[key] for key in BACKBONE+TARGETS]
