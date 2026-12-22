import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1] / 'scripts'))
from repeat_turnover_early_retention_yale import kinetic, peptide_fractions


def test_recovery_excludes_ambiguous_peptides_and_weights_backbones_equally():
    table = pd.DataFrame({'PG.Genes':['A','A','A','A','B'], 'PEP.StrippedSequence':['X','X','Y','Z','Z'],
                          'l':[1.,1.,3.,1.,1.], 'h':[3.,3.,1.,1.,1.]})
    output = peptide_fractions(table, ['A','B'], {}, 'l', 'h')
    np.testing.assert_equal(output, [.5, np.nan])


def test_native_filter_marker_does_not_create_protein_signal():
    table = pd.DataFrame({'PG.Genes':['A','A'], 'PEP.StrippedSequence':['X','Y'],
                          'l':['Filtered','3.0'], 'h':['2.0','1.0']})
    np.testing.assert_equal(peptide_fractions(table, ['A'], {}, 'l','h'), [.75])


def test_kinetic_uses_frozen_single_rate_fallback_and_never_grows_in_projection():
    early = np.array([.9,np.nan,.8,np.nan,.70]);latest = np.array([.81,.81,np.nan,np.nan,.80])
    forecast=kinetic(early,latest,12,1.,np.full(5,.4))
    np.testing.assert_allclose(forecast,[.81*(.81/.9)**1.5,.81**2,.8**6,.4,.80])
