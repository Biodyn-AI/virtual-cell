"""Consumed-field and report helpers for a semantic XLSX model input.

These helpers perform no Excel/package import, source function execution or
simulation. The original model functions and accepted topology stay unchanged.
"""
import math
import numpy as np
import pandas as pd
from vhcell.isosplicer_topology import CONSUMED_COLUMNS


def check_consumed_roundtrip(original,observed):
    """Verify literal model-consumed values, allowing only native gene NA IO."""
    if (not isinstance(original,pd.DataFrame) or not isinstance(observed,pd.DataFrame)
            or original.shape!=observed.shape or list(original.columns)!=list(observed.columns)
            or not set(CONSUMED_COLUMNS)<=set(original.columns)):
        raise ValueError('Exact worksheet shape/header and consumed columns required')
    for column in ['Feature','Strand']:
        values=observed[column].tolist()
        if not all(isinstance(value,str) for value in values) or values!=original[column].tolist():
            raise ValueError('Literal source feature/strand order changed')
    for column in ['Start','End']:
        if not pd.api.types.is_integer_dtype(observed[column].dtype) or not np.array_equal(original[column].to_numpy(),observed[column].to_numpy()):
            raise ValueError('Integer source coordinates changed during Excel IO')
    converted=[]
    for index,(feature,before,after) in enumerate(zip(original['Feature'],original['transcript_id'],observed['transcript_id'])):
        # pandas.read_excel defaults treat the literal gene-row NA as missing.
        # The original getIsoforms reads transcript IDs only from exon rows.
        if feature=='gene' and before=='NA' and pd.isna(after):converted.append(index)
        elif not isinstance(after,str) or before!=after:
            raise ValueError('A model-consumed transcript ID changed')
    return {'passed':True,'consumed_rows':len(observed),'gene_NA_to_missing_rows':converted,
            'integer_coordinates_unchanged':True,'exon_transcript_IDs_unchanged':True,
            'full_nonconsumed_annotation_equality_claimed':False}


def canonical_topology(gene,species):
    """Report the original source's values with order-only canonicalization."""
    volume=float(gene['mRNAV'])
    if not math.isfinite(volume) or volume<=0:raise ValueError('Finite positive source volume formula required')
    return {'gene_length_nt':int(gene['length']),'sites_nt':[int(x) for x in gene['sites']],
        'site_labels':list(gene['top']),
        'site_indices':{kind:{str(site):int(index) for site,index in mapping.items()} for kind,mapping in gene['siteidx'].items()},
        'isoform_label_sets':sorted([list(path) for path in gene['isoforms']]),
        'allowed_splice_pairs':sorted([list(pair) for pair in gene['allowedSplicePairs']]),
        'defined_species':sorted(species),'source_mRNA_volume_L':volume}
