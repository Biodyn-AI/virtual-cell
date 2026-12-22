"""Rebuild the registered EGF RNA research profiles from their frozen calibrations."""
import gzip
from hashlib import sha256
import json

from vhcell.broad_rna_promoters import SELECTED_SHA256, build_broad_rna_sbml
from vhcell.erk_rna_response import apply_erk_rna_response
from vhcell.mixed_rna_promoters import mixed_rna_sbml
from vhcell.rna_kinetics_profiles import KINETICS_DIGESTS, KINETICS_FITS, KINETICS_FIT_DIGESTS, build_kinetics_profile

PROFILE_DIGESTS = {
    **KINETICS_DIGESTS,
    'flat90-rasgrp3-hgf':'bfef1bf93c7f33a6eabc143d45e3a688bfe40d48eb7ee5cfe0dc3e20f467d5e8',
    'flat90-mature-chase':'8265fb82472cc2d2acee573021981025833a6b775480a2f23fc50c74b5d8da12',
    'flat90-pol2':'84f4dbff7108e536a7533016a9db8369a673fc3b218a394f72f9fb915a1ed216',
    'flat90-erk-attenuated':'893a8012335c46e250a28e38dc5e3237041f9e46d6de82e57665786a9268d416',
    'flat90-transient':'39aa16848bd98ab8c1775fb9492ffba382188f65760bca3ace9d34a820b9d7c7',
    'flat90-full':'7cecdb453e74831e04610c1c39015d13a7fee894f3cca5152fce6fd9ffa1425f',
    'flat90':'0166d22b8da8dc9d588922af7fd84aa7f2152d4c06dbabf13f0ee36859697c6f',
    'pooled':'bfd8474dc13a940a6c2316c02542f0febda3ba2845e52ee077bca10cc55154ad',
    'gene-specific':'7c1bb5e3572a199f2bf036e08594868beee75a6ab4b589bf1a371c146a5441c6',
    'mixed-cycle':'91e4c1355e375cf32eeb2c0cf6a5709e7e97efc39d422fdeccf6a4ab03bf4fe8',
    'mixed':'c66cd795f8ada715c3719935ddecfe90727364fee1c170b005e3b13697c46950',
}
FLAT_FITS = {'flat90-erk-attenuated':'flat90_erk_attenuated_fit.json.gz',
             'flat90-rasgrp3-hgf':'flat90_transient_fit.json.gz',
             'flat90-pol2':'flat90_transient_fit.json.gz', 'flat90-mature-chase':'flat90_transient_fit.json.gz',
             'flat90-transient':'flat90_transient_fit.json.gz', 'flat90':'flat90_shrunk_fit.json.gz', 'flat90-full':'flat90_full_fit.json.gz'}
FITS = {'flat90_erk_attenuated_fit.json.gz':'b3e0071890d749b847b14683865632257b4fa645bc9829a7a9f512b570669150',
        'rasgrp3_one_dose_gain.json.gz':'c719f764fbe0fbcd609de8639dd1fb0613f09930f2a7e7b2c07738c2487ea382',
        **KINETICS_FIT_DIGESTS,
        'human_mature_rna_chase_fit.json.gz':'6b5096438bcf78523ec488ac1954c9028919a8afcf4206aca9f3202fa7c194df',
        'pol2_transient_promoter_fit.json.gz':'cb0b57d5158803eb2d00225fde1ad7a25e5447af815767bb8f3e5678da490526',
        'flat90_transient_fit.json.gz':'72d96e5bf74b0d4b99e4ac11c041216e699dc70a6f6cd77dc68c16d0d7f4fe2d',
        'flat90_full_fit.json.gz':'4ef22ae404d9d5e1a64666c013c4e0086e6cde8a4abf99f9e0a48d6619663425',
        'flat90_shrunk_fit.json.gz':'67063c30b51a79b64145e496de8c4a769b5f5604d03ecc090a7723133f9ef86e',
        'e2f_cycle_fit.json.gz':'26fb3d18e1f151fe31d954c87f15c7440ddca4b23cb4cf8c4fcf208d8146cf0b',
        'broad_rna_promoter_fit.json':'89b314942d49aee09e29ac70de1983d78054f785d45deb622cacd56cc1551c0f',
        'erk_broad_rna_fit.json':'97a4ae64fc0af34bc2c6cbae4f637599627602a5a79bb356265f3335f6ef7037'}


def build_research_profile(parent, profile, directory):
    if sha256(parent.encode()).hexdigest() != SELECTED_SHA256 or profile not in PROFILE_DIGESTS:
        raise ValueError('RNA research profiles require the frozen EGF MYC-only background')
    fit_digests = {}
    def read_fit(name):
        body = (directory/name).read_bytes()
        if sha256(body).hexdigest() != FITS[name]:
            raise ValueError('RNA calibration checksum mismatch for '+name)
        fit_digests[name] = FITS[name]
        return json.loads(gzip.decompress(body) if name.endswith('.gz') else body)

    use_cycle = profile == 'mixed-cycle' or profile in FLAT_FITS or profile in KINETICS_FITS
    if profile in ('pooled','mixed') or use_cycle:
        parameters = read_fit('broad_rna_promoter_fit.json')['parameters']
        odds, fraction = parameters['foxo_odds'],parameters['inducible_fraction']
    if profile in ('gene-specific','mixed') or use_cycle:
        gains = read_fit('erk_broad_rna_fit.json')['gains']
    if profile == 'pooled':
        model,_ = build_broad_rna_sbml(parent,odds,fraction)
    elif profile == 'gene-specific':
        model = apply_erk_rna_response(parent,gains)
    else:
        model = mixed_rna_sbml(parent,gains,odds,fraction)
    extra_evidence = {}
    if use_cycle:
        from vhcell.e2f_cycle_promoters import TARGETS, apply_cycle_gain
        fitted = read_fit('e2f_cycle_fit.json.gz')
        model = apply_cycle_gain(model, fitted['chosen_gain'])
        extra_evidence = dict(cell_cycle_training_series='GSE282654', additional_rna_genes=sorted(TARGETS),
                              mixed_parent_sha256=PROFILE_DIGESTS['mixed'],
                              cell_cycle_evidence='docs/COMBINED_CELL_CYCLE_RNA.md')
    if profile in KINETICS_FITS:
        model, kinetics_evidence = build_kinetics_profile(model,profile,read_fit(KINETICS_FITS[profile]))
        extra_evidence.update(kinetics_evidence)
    if profile in FLAT_FITS:
        from vhcell.flat_rna_promoters import apply_flat_promoters
        flat_fit = read_fit(FLAT_FITS[profile])
        if profile in ('flat90-pol2','flat90-mature-chase','flat90-rasgrp3-hgf'):
            occupancy = read_fit('pol2_transient_promoter_fit.json.gz')
            for gene, edit in occupancy['edits'].items():
                flat_fit['transient_gains'][gene] = edit['new_gain']
            extra_evidence.update(occupancy_training_series='GSE94062', occupancy_adjusted_genes=sorted(occupancy['edits']),
                                  occupancy_evidence='docs/POL2_TRANSIENT_PROMOTER_PROTOCOL.md')
        if profile=='flat90-rasgrp3-hgf':
            donor=read_fit('rasgrp3_one_dose_gain.json.gz')
            flat_fit['transient_gains']['RASGRP3']=donor['estimated_gain']
            extra_evidence.update(rasgrp3_training_series='GSE52096',rasgrp3_dose_label=donor['source_dose_label'])
        constitutive_parent = model
        model = apply_flat_promoters(constitutive_parent, flat_fit['gains'], transient=flat_fit.get('transient_gains'))
        if profile == 'flat90-mature-chase':
            from vhcell.flat_rna_promoters import constitutive_rates
            from vhcell.rna_kinetics_profiles import apply_turnover
            chase = read_fit('human_mature_rna_chase_fit.json.gz')
            if sha256(model.encode()).hexdigest() != chase['parent_sha256'] or chase['parent_sha256'] != PROFILE_DIGESTS['flat90-pol2']:
                raise ValueError('Late RNA cohort calibration has a different parent')
            factors = chase['models']['shrunk']['multipliers']
            model = apply_turnover(model,constitutive_rates(constitutive_parent,flat_fit['gains']),factors)
            extra_evidence.update(effective_rna_turnover_multipliers=factors,kinetics_parent_sha256=chase['parent_sha256'],
                                  kinetics_training_series='ENCODE MCF10A BrU 2h and 6h',
                                  kinetics_evidence='docs/HUMAN_MATURE_RNA_CHASE_PROTOCOL.md')
        extra_evidence.update(additional_rna_genes=sorted(TARGETS.keys() | flat_fit['gains'].keys()),
                              quarantined_rna=flat_fit['quarantined'], flat_training_series=flat_fit['training_series'],
                              flat_training_fraction=flat_fit['strength'], flat_parent_sha256=PROFILE_DIGESTS['mixed-cycle'],
                              flat_evidence='docs/FLAT_90_PROMOTER_MODEL.md')
        if profile == 'flat90-erk-attenuated':
            extra_evidence.update(upstream_gain_factor=flat_fit['chosen_factor'],attenuated_upstream_rna=flat_fit['upstream'],
                                  attenuation_evidence='docs/FLAT90_ERK_FEEDBACK_ATTENUATION.md')
        if profile in ('flat90-transient','flat90-pol2','flat90-mature-chase','flat90-rasgrp3-hgf'):
            extra_evidence.update(transient_evidence='docs/FLAT90_TRANSIENT_RESPONSE.md',
                                  early_rna_unavailable=flat_fit['early_unavailable'])
    if sha256(model.encode()).hexdigest() != PROFILE_DIGESTS[profile]:
        raise ValueError('RNA profile differs from the registered EGF forecast')
    return model, dict(profile=profile, status='research', training_series='GSE69822', fit_sha256=fit_digests,
                       parent_sha256=SELECTED_SHA256, sbml_sha256=PROFILE_DIGESTS[profile],
                       evidence=['docs/BROAD_RNA_PREDICTION_PROTOCOL.md','docs/BROAD_RNA_EXTERNAL_TRANSFER.md'], **extra_evidence)
