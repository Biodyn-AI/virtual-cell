"""Compose FOS and MYC research revisions on the DUSP6-feedback background."""
from hashlib import sha256
import json


FITS = {
    'FOS': ('fos_refractory_gse69822_fit.json', 'c64de0f0c7265914e44617db6159420a9738a38b59f3297160ac7dd4545fddba'),
    'MYC': ('myc_transcription_gain_fit.json', '092f40715b1d1ddca45e57922354605c4b9d8479234aeed3af0dbb961f007481'),
}
VARIANTS = {'native': (), 'fos_only': ('FOS',), 'myc_only': ('MYC',), 'revised': ('FOS', 'MYC')}


def load_fit(directory, gene):
    filename, digest = FITS[gene]
    body = (directory / filename).read_bytes()
    if sha256(body).hexdigest() != digest:
        raise ValueError(f'{gene} calibration checksum mismatch')
    return json.loads(body)


def apply_expression_revision(sbml, variant, directory):
    if variant not in VARIANTS:
        raise ValueError('Unknown expression revision')
    provenance = {}
    for gene in VARIANTS[variant]:
        fit = load_fit(directory, gene)
        if gene == 'FOS':
            from vhcell.fos_refractory import FosRefractory, build_fos_sbml
            parameters = fit['parameters']
            sbml = build_fos_sbml(sbml, FosRefractory(**parameters))
        else:
            from vhcell.myc_transcription import apply_myc_gain_sbml
            parameters = {'gain_fraction': fit['gain_fraction']}
            sbml = apply_myc_gain_sbml(sbml, **parameters)
        provenance[gene] = dict(fit_sha256=FITS[gene][1], parameters=parameters)
    return sbml, provenance
