"""Reconstruct the frozen EIF4EBP1–EIF4E complex protection scenario on its flat90 parent."""
from hashlib import sha256
import json

from vhcell.bound_eif4ebp1 import apply_protection
from vhcell.rna_regulation_profiles import PROFILE_DIGESTS


PROTECTED_SHA = '8d728a4a850fc222c608539d491b42dfd58809bb0da678dc02e57f7b8205a885'
RECEIPT_SHA = '3d8e41354eef046bddece98e2383a2eb8632518c9053195613c609e3fdaaac41'
SCALES = dict(complex_loss=0.12843389213940398, EIF4EBP1_birth=0.21915379512932887,
              EIF4E_birth=0.5980947200902538)


def protected_flat90(parent, directory):
    body = (directory/'flat90_bound_eif4ebp1.json').read_bytes()
    if sha256(body).hexdigest() != RECEIPT_SHA:
        raise ValueError('Changed EIF4EBP1 protection calibration receipt')
    receipt = json.loads(body)
    if (sha256(parent.encode()).hexdigest() != receipt['parent_sha256']
            or receipt['parent_sha256'] != PROFILE_DIGESTS['flat90'] or receipt['scales'] != SCALES):
        raise ValueError('EIF4EBP1 protection requires its registered flat90 parent and basal factors')
    candidate = apply_protection(parent, SCALES)
    if receipt['variant_sha256'] != PROTECTED_SHA or sha256(candidate.encode()).hexdigest() != PROTECTED_SHA:
        raise ValueError('Reconstructed EIF4EBP1 protection model differs from its frozen identity')
    return candidate, dict(profile='protected-4ebp1', parent_sha256=receipt['parent_sha256'], sbml_sha256=PROTECTED_SHA,
                           calibration_sha256=RECEIPT_SHA, scales=dict(SCALES))
