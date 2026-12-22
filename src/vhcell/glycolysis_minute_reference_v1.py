"""A new M/min reference transcribed from pinned Glycolysis.jl v0.7.6.

This pure core supplies no solver, biological calibration, uncertainty sampling,
reporter conversion or connection to another model. It never executes Julia.
The source's rate comments say M/s while its parameter documentation supports
M/min. This NEW convention declares all four direct capacities M/min as well.
It does not establish the clock or dependency identity of a published experiment.
"""
# Source rate laws and parameter expressions are reused under the MIT License:
# Copyright (c) 2022 Denis Titov <titov@berkeley.edu> and contributors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
from collections.abc import Mapping
import math
from types import MappingProxyType, SimpleNamespace

SOURCE_COMMIT = 'e057445745be9e440c2d790c02a65b86f1048f18'
SOURCE_SHA256 = MappingProxyType({
    'src/enzyme_rates.jl': '743581f2836471986243a81cfeaea5a40642d7a872106da2375b96399df4996b',
    'src/ODEs.jl': '0379437469a3bdd9dcf2a676bba9c0ad592627c8df89bdccea9206574147fc3c',
    'src/model_parameters.jl': '1bb7ed565d75ab026b03b359b9b09ef19259bdf0d07f1dad4d3ac100e962546c',
})
CONCENTRATION_UNIT = 'M'
TIME_UNIT = 'minute'
DIRECT_CAPACITY_UNIT = 'M/min'
WATER_FRACTION = 0.66
CYTOSOL_FRACTION = 0.66
CELL_PROTEIN_DENSITY = 0.2  # mg protein per microlitre of whole-cell volume.
CELL_VOLUME_CORRECTION = WATER_FRACTION * CYTOSOL_FRACTION

# Literal source means in source order. Only the uncertainty term is omitted.
# Volume factors remain visible instead of hiding them in rounded decimal dumps.
_NOMINAL_PARAMETERS = {
    'GLUT_Km_Glucose': 20e-3,
    'GLUT_Conc': (CELL_PROTEIN_DENSITY / CELL_VOLUME_CORRECTION) * (1.4e-4),
    'GLUT_Vmax': 1100.0,
    'GLUT_Keq': 1.0,
    'GLUT_MW': 54084.0 / 1000,
    'HK1_K_Glucose': 4.9e-8,
    'HK1_K_a_ATP': 9.3e-7,
    'HK1_β_Glucose_ATP': 0.0016,
    'HK1_K_G6P': 480e-6,
    'HK1_K_a_ADP': 390e-6,
    'HK1_K_a_G6P_cat': 33e-6,
    'HK1_K_i_G6P_reg': 6.9e-6,
    'HK1_K_a_Pi': 460e-6,
    'HK1_Conc': (CELL_PROTEIN_DENSITY / CELL_VOLUME_CORRECTION) * (6.0e-4),
    'HK1_Vmax': 53.0,
    'HK1_Keq': 2700.0,
    'HK1_MW': 102486.0 / 1000,
    'GPI_Km_G6P': 330e-6,
    'GPI_Km_F6P': 70e-6,
    'GPI_Conc': (CELL_PROTEIN_DENSITY / CELL_VOLUME_CORRECTION) * (1.4e-3),
    'GPI_Vmax': 790.0,
    'GPI_Keq': 0.36,
    'GPI_MW': 63147.0 / 1000,
    'PFKP_L': 6.9,
    'PFKP_K_a_F6P': 1.7e-3,
    'PFKP_K_ATP': 250e-6,
    'PFKP_K_F16BP': 1.5e-3,
    'PFKP_K_ADP': 360e-6,
    'PFKP_K_Phosphate': 1.1e-3,
    'PFKP_K_a_ADP_reg': 340e-6,
    'PFKP_K_i_ATP_reg': 1.1e-3,
    'PFKP_K_a_F26BP': 3.4e-7,
    'PFKP_K_i_F26BP': 1.1e-6,
    'PFKP_K_i_Citrate': 3.6e-3,
    'PFKP_Conc': (CELL_PROTEIN_DENSITY / CELL_VOLUME_CORRECTION) * (8.6e-4),
    'PFKP_Vmax': 80,
    'PFKP_Keq': 760.0,
    'PFKP_MW': 85596.0 / 1000,
    'ALDO_Km_F16BP': 17e-6,
    'ALDO_Km_DHAP': 430e-6,
    'ALDO_Kd_DHAP': 12e-6,
    'ALDO_Km_GAP': 17e-6,
    'ALDO_Ki_GAP': 1.8e-6,
    'ALDO_Conc': (CELL_PROTEIN_DENSITY / CELL_VOLUME_CORRECTION) * (3.0e-3),
    'ALDO_Vmax': 29,
    'ALDO_Keq': 2.7e-6,
    'ALDO_MW': 39420.0 / 1000,
    'TPI_Km_DHAP': 470e-6,
    'TPI_Km_GAP': 11e-6,
    'TPI_Conc': (CELL_PROTEIN_DENSITY / CELL_VOLUME_CORRECTION) * (3.0e-3),
    'TPI_Vmax': 6600.0,
    'TPI_Keq': 0.0045,
    'TPI_MW': 26669.0 / 1000,
    'GAPDH_L': 2.9,
    'GAPDH_K_GAP': 1.7e-6,
    'GAPDH_K_a_NAD': 78e-6,
    'GAPDH_K_i_NAD': 130e-6,
    'GAPDH_K_a_Phosphate': 1.5e-3,
    'GAPDH_K_i_Phosphate': 5.5e-3,
    'GAPDH_K_BPG': 0.82e-6,
    'GAPDH_K_a_NADH': 12e-6,
    'GAPDH_K_i_NADH': 2.5e-6,
    'GAPDH_β_i_BPG': 0.22,
    'GAPDH_Conc': (CELL_PROTEIN_DENSITY / CELL_VOLUME_CORRECTION) * (5.6e-3),
    'GAPDH_Vmax': 130,
    'GAPDH_Keq': 68,
    'GAPDH_MW': 36053.0 / 1000,
    'PGK_K_BPG': 3e-6,
    'PGK_K_ADP': 42e-6,
    'PGK_K_ThreePG': 660e-6,
    'PGK_K_ATP': 580e-6,
    'PGK_α': 2.1,
    'PGK_β': 0.22,
    'PGK_γ': 2.0,
    'PGK_Conc': (CELL_PROTEIN_DENSITY / CELL_VOLUME_CORRECTION) * (3.9e-3),
    'PGK_Vmax': 3500.0,
    'PGK_Keq': 2000,
    'PGK_MW': 44615.0 / 1000,
    'PGM_Km_ThreePG': 270e-6,
    'PGM_Km_TwoPG': 19e-6,
    'PGM_Conc': (CELL_PROTEIN_DENSITY / CELL_VOLUME_CORRECTION) * (2.3e-3),
    'PGM_Vmax': 3000,
    'PGM_Keq': 0.18,
    'PGM_MW': 28804.0 / 1000,
    'ENO_Km_TwoPG': 40e-6,
    'ENO_Km_PEP': 160e-6,
    'ENO_Conc': (CELL_PROTEIN_DENSITY / CELL_VOLUME_CORRECTION) * (9.6e-3),
    'ENO_Vmax': 71,
    'ENO_Keq': 4.4,
    'ENO_MW': 47169.0 / 1000,
    'PKM2_L': 26.0,
    'PKM2_Vmax_a': 540.0,
    'PKM2_Vmax_i': 86.0,
    'PKM2_K_a_PEP': 150e-6,
    'PKM2_K_ADP': 320e-6,
    'PKM2_K_Pyruvate': 1800e-6,
    'PKM2_K_ATP': 940e-6,
    'PKM2_K_a_F16BP': 1.4e-6,
    'PKM2_K_a_Phenylalanine': 2100e-6,
    'PKM2_K_i_PEP': 2400e-6,
    'PKM2_K_i_Phenylalanine': 200e-6,
    'PKM2_β_i_PEP_ATP': 12.0,
    'PKM2_Keq': 20000.0,
    'PKM2_Conc': (CELL_PROTEIN_DENSITY / CELL_VOLUME_CORRECTION) * (7.5e-3),
    'PKM2_MW': 57937.0 / 1000,
    'LDH_Km_Pyruvate': 140e-6,
    'LDH_Km_NADH': 20e-6,
    'LDH_Km_Lactate': 6.6e-3,
    'LDH_Km_NAD': 220e-6,
    'LDH_Kd_NADH': 5.7e-6,
    'LDH_Kd_NAD': 810e-6,
    'LDH_Conc': (CELL_PROTEIN_DENSITY / CELL_VOLUME_CORRECTION) * (5.1e-3),
    'LDH_Vmax': 320,
    'LDH_Keq': 13000,
    'LDH_MW': 36689.0 / 1000,
    'MCT_Km_Lactate': 5.5e-3,
    'MCT_Conc': (CELL_PROTEIN_DENSITY / CELL_VOLUME_CORRECTION) * (1.5e-4),
    'MCT_Vmax': 470.0,
    'MCT_Keq': 1.0,
    'MCT_MW': 53944.0 / 1000,
    'AK_Km_ADP': 0.12e-3,
    'AK_Km_ATP': 0.11e-3,
    'AK_Km_AMP': 0.09e-3,
    'AK_Vmax': 0.03,
    'AK_Keq': 0.48,
    'AK_MW': 21635.0 / 1000,
    'NDPK_Km_ATP': 2e-3,
    'NDPK_Km_ADP': 0.1e-3,
    'NDPK_Km_NTP': 0.5e-3,
    'NDPK_Km_NDP': 0.2e-3,
    'NDPK_Vmax': 0.0,
    'NDPK_Keq': 2.16,
    'NDPK_MW': 17149.0 / 1000,
    'CK_Km_ATP': 0.16e-3,
    'CK_Km_ADP': 0.11e-3,
    'CK_Km_Phosphocreatine': 0.9e-3,
    'CK_Km_Creatine': 2.3e-3,
    'CK_Vmax': 0.0,
    'CK_Keq': 0.00598,
    'CK_MW': 17149.0 / 1000,
    'ATPase_Km_ATP': 1e-6,
    'ATPase_Km_ADP': 1e-3,
    'ATPase_Km_Phosphate': 1e-3,
    'ATPase_Keq': 83000.0,
    'ATPase_Vmax': 0.0002,
}

_NOMINAL_INITIAL_STATE = {
    'Glucose_media': 25e-3,
    'Glucose': (4.1e-3) / CELL_VOLUME_CORRECTION,
    'G6P': (1.7e-4) / CELL_VOLUME_CORRECTION,
    'F6P': (9.8e-5) / CELL_VOLUME_CORRECTION,
    'F16BP': (5.5e-4) / CELL_VOLUME_CORRECTION,
    'GAP': (9.6e-5) / CELL_VOLUME_CORRECTION,
    'DHAP': (8.2e-4) / CELL_VOLUME_CORRECTION,
    'BPG': (1.1e-6) / CELL_VOLUME_CORRECTION,
    'ThreePG': (1.6e-3) / CELL_VOLUME_CORRECTION,
    'TwoPG': (4.9e-4) / CELL_VOLUME_CORRECTION,
    'PEP': (9.7e-5) / CELL_VOLUME_CORRECTION,
    'Pyruvate': (6.1e-4) / CELL_VOLUME_CORRECTION,
    'Lactate': (9.6e-3) / CELL_VOLUME_CORRECTION,
    'Lactate_media': 2e-3,
    'ATP': (3.6e-3) / CELL_VOLUME_CORRECTION,
    'ADP': (7.3e-4) / CELL_VOLUME_CORRECTION,
    'AMP': (1.6e-4) / CELL_VOLUME_CORRECTION,
    'Phosphate': (4.0e-3) / CELL_VOLUME_CORRECTION,
    'NTP': (0.00186) / CELL_VOLUME_CORRECTION,
    'NDP': (0.000354) / CELL_VOLUME_CORRECTION,
    'Phosphocreatine': 0.003 / CELL_VOLUME_CORRECTION,
    'Creatine': 0.0003 / CELL_VOLUME_CORRECTION,
    'NAD': (9.2e-4) / CELL_VOLUME_CORRECTION,
    'NADH': (8.4e-5) / CELL_VOLUME_CORRECTION,
    'F26BP': 0.0 / CELL_VOLUME_CORRECTION,
    'Citrate': 0.0 / CELL_VOLUME_CORRECTION,
    'Phenylalanine': 0.0 / CELL_VOLUME_CORRECTION,
}
PARAMETER_NAMES = tuple(_NOMINAL_PARAMETERS)
STATE_NAMES = tuple(_NOMINAL_INITIAL_STATE)
RATE_NAMES = ('GLUT', 'HK1', 'GPI', 'PFKP', 'ALDO', 'TPI', 'GAPDH', 'PGK',
    'PGM', 'ENO', 'PKM2', 'LDH', 'MCT', 'AK', 'NDPK', 'CK', 'ATPase')


def nominal_parameters():
    """Return a fresh dictionary of static nominal means, not evaluated rates."""
    return dict(_NOMINAL_PARAMETERS)


def nominal_initial_state():
    """Return source initialization in cytosolic M; no steady state is asserted."""
    return dict(_NOMINAL_INITIAL_STATE)


_NONNEGATIVE_PARAMETERS = frozenset(name for name in PARAMETER_NAMES
    if '_Vmax' in name or name.endswith('_Conc') or name.endswith('_L'))


def _finite_scalar(value, label):
    if type(value) not in (int, float):
        raise ValueError(label + ': finite nonboolean numerical scalar required')
    try:
        value = float(value)
    except (OverflowError, ValueError) as error:
        raise ValueError(label + ': numerical scalar is unrepresentable') from error
    if not math.isfinite(value):
        raise ValueError(label + ': finite numerical scalar required')
    return value


def _validated(values, names, label, parameters=False):
    if not isinstance(values, Mapping) or set(values) != set(names):
        raise ValueError(label + ': exact source field names required')
    converted = {}
    for name in names:
        value = _finite_scalar(values[name], label + '.' + name)
        nonnegative = not parameters or name in _NONNEGATIVE_PARAMETERS
        if value < 0 or (not nonnegative and value == 0):
            raise ValueError(label + '.' + name + ': outside declared nonnegative/positive domain')
        converted[name] = value
    return SimpleNamespace(**converted)


# These seventeen arithmetic bodies are literal transcriptions of the pinned
# source. Private local partition names and parentheses retain source structure.
# Validation and finite-result checks live at the public rates() boundary.


def _rate_GLUT(s, p):
    Rate = (
        (
            (p.GLUT_Vmax * p.GLUT_Conc / p.GLUT_Km_Glucose) *
            (s.Glucose_media - (1 / p.GLUT_Keq) * s.Glucose) /
            (1 + s.Glucose_media / p.GLUT_Km_Glucose + s.Glucose / p.GLUT_Km_Glucose)
        )
    )
    return Rate


def _rate_HK1(s, p):
    Z = (
        (
            (
                1 +
                (s.Glucose / p.HK1_K_Glucose) +
                (s.ATP / p.HK1_K_a_ATP) +
                (s.G6P / p.HK1_K_G6P) +
                (s.G6P / p.HK1_K_a_G6P_cat) +
                (s.ADP / p.HK1_K_a_ADP) +
                (p.HK1_β_Glucose_ATP) * (s.Glucose / p.HK1_K_Glucose) * (s.ATP / p.HK1_K_a_ATP) +
                (s.Glucose / p.HK1_K_Glucose) * (s.ADP / p.HK1_K_a_ADP) +
                (s.Glucose / p.HK1_K_Glucose) * (s.G6P / p.HK1_K_a_G6P_cat) +
                (s.G6P / p.HK1_K_G6P) * (s.ADP / p.HK1_K_a_ADP) +
                (s.G6P / p.HK1_K_G6P) * (s.G6P / p.HK1_K_a_G6P_cat)
            ) * (1 + (s.Phosphate / p.HK1_K_a_Pi)) +
            (1 + (s.Glucose / p.HK1_K_Glucose) + (s.G6P / p.HK1_K_G6P)) * (s.G6P / p.HK1_K_i_G6P_reg)
        )
    )
    Rate = (
        (
                (
                    p.HK1_Vmax *
                    p.HK1_Conc *
                    (p.HK1_β_Glucose_ATP) *
                    (1 / p.HK1_K_Glucose) *
                    (1 / p.HK1_K_a_ATP) *
                    (1 + (s.Phosphate / p.HK1_K_a_Pi))
                ) * (s.Glucose * s.ATP - s.G6P * s.ADP / p.HK1_Keq)
            ) / Z
    )
    return Rate


def _rate_GPI(s, p):
    Rate = (
        (
            (p.GPI_Vmax * p.GPI_Conc / p.GPI_Km_G6P) * (s.G6P - (1 / p.GPI_Keq) * s.F6P) /
            (1 + s.G6P / p.GPI_Km_G6P + s.F6P / p.GPI_Km_F6P)
        )
    )
    return Rate


def _rate_PFKP(s, p):
    Z_a_cat = (
        (
            1 +
            (s.F6P / p.PFKP_K_a_F6P) +
            (s.ATP / p.PFKP_K_ATP) +
            (s.F16BP / p.PFKP_K_F16BP) +
            (s.ADP / p.PFKP_K_ADP) +
            (s.F6P / p.PFKP_K_a_F6P) * (s.ATP / p.PFKP_K_ATP) +
            (s.F16BP / p.PFKP_K_F16BP) * (s.ADP / p.PFKP_K_ADP)
        )
    )
    Z_i_cat = (
        (
            1 +
            (s.ATP / p.PFKP_K_ATP) +
            (s.F16BP / p.PFKP_K_F16BP) +
            (s.ADP / p.PFKP_K_ADP) +
            (s.F16BP / p.PFKP_K_F16BP) * (s.ADP / p.PFKP_K_ADP)
        )
    )
    Z_a_reg = (
        (
            (1 + s.Phosphate / p.PFKP_K_Phosphate) *
            (1 + s.ADP / p.PFKP_K_a_ADP_reg) *
            (1 + s.F26BP / p.PFKP_K_a_F26BP)
        )
    )
    Z_i_reg = (
        (
            (1 + s.ATP / p.PFKP_K_i_ATP_reg + s.Phosphate / p.PFKP_K_Phosphate) *
            (1 + s.F26BP / p.PFKP_K_i_F26BP) *
            (1 + s.Citrate / p.PFKP_K_i_Citrate)
        )
    )
    Rate = (
        p.PFKP_Vmax *
            p.PFKP_Conc *
            (s.F6P * s.ATP - s.F16BP * s.ADP / p.PFKP_Keq) *
            (1 / p.PFKP_K_a_F6P) *
            (1 / p.PFKP_K_ATP) *
            (Z_a_cat**3) *
            (Z_a_reg**4) / ((Z_a_cat**4) * (Z_a_reg**4) + p.PFKP_L * (Z_i_cat**4) * (Z_i_reg**4))
    )
    return Rate


def _rate_ALDO(s, p):
    Rate = (
        (
            (p.ALDO_Vmax * p.ALDO_Conc / p.ALDO_Km_F16BP) * (
                (s.F16BP - (1 / p.ALDO_Keq) * (s.DHAP * s.GAP)) / (
                    1 +
                    s.GAP * s.DHAP / (p.ALDO_Kd_DHAP * p.ALDO_Km_GAP) +
                    s.DHAP / p.ALDO_Kd_DHAP +
                    s.F16BP * s.GAP / (p.ALDO_Ki_GAP * p.ALDO_Km_F16BP) +
                    s.F16BP / p.ALDO_Km_F16BP +
                    s.GAP * p.ALDO_Km_DHAP / (p.ALDO_Kd_DHAP * p.ALDO_Km_GAP)
                )
            )
        )
    )
    return Rate


def _rate_TPI(s, p):
    Rate = (
        (
            (p.TPI_Vmax * p.TPI_Conc / p.TPI_Km_DHAP) * (s.DHAP - (1 / p.TPI_Keq) * s.GAP) /
            (1 + (s.DHAP / p.TPI_Km_DHAP) + (s.GAP / p.TPI_Km_GAP))
        )
    )
    return Rate


def _rate_GAPDH(s, p):
    Z_a = (
        (
                1 +
                s.GAP / p.GAPDH_K_GAP * (1 + s.Phosphate / p.GAPDH_K_a_Phosphate) +
                s.BPG / p.GAPDH_K_BPG
            ) * (1 + s.NAD / p.GAPDH_K_a_NAD + s.NADH / p.GAPDH_K_a_NADH)
    )
    Z_i = (
        (1 + s.NAD / p.GAPDH_K_i_NAD) * (
                1 +
                s.GAP / p.GAPDH_K_GAP * (1 + s.Phosphate / p.GAPDH_K_i_Phosphate) +
                s.BPG / p.GAPDH_K_BPG
            ) +
            s.NADH / p.GAPDH_K_i_NADH * (
                1 +
                s.GAP / p.GAPDH_K_GAP * (1 + s.Phosphate / p.GAPDH_K_i_Phosphate) +
                p.GAPDH_β_i_BPG * s.BPG / p.GAPDH_K_BPG
            )
    )
    Rate = (
        (
            (
                p.GAPDH_Vmax * p.GAPDH_Conc /
                (p.GAPDH_K_GAP * p.GAPDH_K_a_NAD * p.GAPDH_K_a_Phosphate)
            ) *
            Z_a**3 *
            (s.GAP * s.NAD * s.Phosphate - (1 / p.GAPDH_Keq) * s.BPG * s.NADH) / (Z_a**4 + p.GAPDH_L * Z_i**4)
        )
    )
    return Rate


def _rate_PGK(s, p):
    Rate = (
        (
            (p.PGK_Vmax * p.PGK_Conc / (p.PGK_α * p.PGK_K_BPG * p.PGK_K_ADP)) *
            (s.BPG * s.ADP - (1 / p.PGK_Keq) * (s.ThreePG * s.ATP)) / (
                1 +
                s.BPG / p.PGK_K_BPG +
                s.ADP / p.PGK_K_ADP +
                s.ThreePG / p.PGK_K_ThreePG +
                s.ATP / p.PGK_K_ATP +
                s.BPG * s.ADP / (p.PGK_α * p.PGK_K_BPG * p.PGK_K_ADP) +
                s.ThreePG * s.ATP / (p.PGK_β * p.PGK_K_ThreePG * p.PGK_K_ATP) +
                s.ThreePG * s.ADP / (p.PGK_γ * p.PGK_K_ThreePG * p.PGK_K_ADP)
            )
        )
    )
    return Rate


def _rate_PGM(s, p):
    Rate = (
        (
            (p.PGM_Vmax * p.PGM_Conc / p.PGM_Km_ThreePG) *
            (s.ThreePG - (1 / p.PGM_Keq) * s.TwoPG) /
            (1 + s.ThreePG / p.PGM_Km_ThreePG + s.TwoPG / p.PGM_Km_TwoPG)
        )
    )
    return Rate


def _rate_ENO(s, p):
    Rate = (
        (
            (p.ENO_Vmax * p.ENO_Conc / p.ENO_Km_TwoPG) * (s.TwoPG - (1 / p.ENO_Keq) * s.PEP) /
            (1 + s.TwoPG / p.ENO_Km_TwoPG + s.PEP / p.ENO_Km_PEP)
        )
    )
    return Rate


def _rate_PKM2(s, p):
    Z_a_cat = (
        (
            1 +
            (s.PEP / p.PKM2_K_a_PEP) +
            (s.ATP / p.PKM2_K_ATP) +
            (s.ADP / p.PKM2_K_ADP) +
            (s.PEP / p.PKM2_K_a_PEP) * (s.ADP / p.PKM2_K_ADP) +
            (s.Pyruvate / p.PKM2_K_Pyruvate) * (s.ATP / p.PKM2_K_ATP) +
            (s.PEP / p.PKM2_K_a_PEP) * (s.ATP / p.PKM2_K_ATP) +
            (s.Pyruvate / p.PKM2_K_Pyruvate) * (s.ADP / p.PKM2_K_ADP)
        )
    )
    Z_i_cat = (
        (
            1 +
            (s.PEP / p.PKM2_K_i_PEP) +
            (s.ATP / p.PKM2_K_ATP) +
            (s.ADP / p.PKM2_K_ADP) +
            (s.PEP / p.PKM2_K_i_PEP) * (s.ADP / p.PKM2_K_ADP) +
            (s.Pyruvate / p.PKM2_K_Pyruvate) * (s.ATP / p.PKM2_K_ATP) +
            p.PKM2_β_i_PEP_ATP * (s.PEP / p.PKM2_K_i_PEP) * (s.ATP / p.PKM2_K_ATP) +
            (s.Pyruvate / p.PKM2_K_Pyruvate) * (s.ADP / p.PKM2_K_ADP)
        )
    )
    Z_a_reg = (
        ((1 + s.F16BP / p.PKM2_K_a_F16BP) * (1 + s.Phenylalanine / p.PKM2_K_a_Phenylalanine))
    )
    Z_i_reg = (
        (1 + s.Phenylalanine / p.PKM2_K_i_Phenylalanine)
    )
    Rate = (
        p.PKM2_Conc *
            (s.ADP * s.PEP - s.ATP * s.Pyruvate / p.PKM2_Keq) *
            (
                (p.PKM2_Vmax_a * (1.0 / p.PKM2_K_a_PEP) * (1.0 / p.PKM2_K_ADP)) *
                (Z_a_cat**3) *
                (Z_a_reg**4) +
                p.PKM2_L *
                (p.PKM2_Vmax_i * (1.0 / p.PKM2_K_i_PEP) * (1.0 / p.PKM2_K_ADP)) *
                (Z_i_cat**3) *
                (Z_i_reg**4)
            ) / ((Z_a_cat**4) * (Z_a_reg**4) + p.PKM2_L * (Z_i_cat**4) * (Z_i_reg**4))
    )
    return Rate


def _rate_LDH(s, p):
    Rate = (
        (
            (p.LDH_Vmax * p.LDH_Conc / (p.LDH_Km_Pyruvate * p.LDH_Kd_NADH)) *
            (s.Pyruvate * s.NADH - (1 / p.LDH_Keq) * (s.Lactate * s.NAD)) / (
                1 +
                s.Pyruvate * p.LDH_Km_NADH / (p.LDH_Kd_NADH * p.LDH_Km_Pyruvate) +
                s.Lactate * p.LDH_Km_NAD / (p.LDH_Kd_NAD * p.LDH_Km_Lactate) +
                s.NADH / p.LDH_Kd_NADH +
                s.Lactate * s.NAD / (p.LDH_Kd_NAD * p.LDH_Km_Lactate) +
                s.Lactate * s.NADH * p.LDH_Km_NAD /
                (p.LDH_Kd_NAD * p.LDH_Kd_NADH * p.LDH_Km_Lactate) +
                s.Pyruvate * s.NADH / (p.LDH_Kd_NADH * p.LDH_Km_Pyruvate) +
                s.NAD / p.LDH_Kd_NAD +
                s.Pyruvate * s.NAD * p.LDH_Km_NADH /
                (p.LDH_Kd_NAD * p.LDH_Kd_NADH * p.LDH_Km_Pyruvate)
            )
        )
    )
    return Rate


def _rate_MCT(s, p):
    Rate = (
        (
            (p.MCT_Vmax * p.MCT_Conc / p.MCT_Km_Lactate) *
            (s.Lactate - (1 / p.MCT_Keq) * s.Lactate_media) /
            (1 + s.Lactate / p.MCT_Km_Lactate + s.Lactate_media / p.MCT_Km_Lactate)
        )
    )
    return Rate


def _rate_AK(s, p):
    Rate = (
        (
            (p.AK_Vmax / (p.AK_Km_ADP**2)) * (s.ADP**2 - (1 / p.AK_Keq) * (s.ATP * s.AMP)) / (
                (1 + s.ADP / p.AK_Km_ADP + s.ATP / p.AK_Km_ATP) *
                (1 + s.ADP / p.AK_Km_ADP + s.AMP / p.AK_Km_AMP)
            )
        )
    )
    return Rate


def _rate_NDPK(s, p):
    Rate = (
        (
            (p.NDPK_Vmax / (p.NDPK_Km_ATP * p.NDPK_Km_NDP)) * (
                (s.ATP * s.NDP - (1 / p.NDPK_Keq) * (s.NTP * s.ADP)) / (
                    (1 + s.ATP / p.NDPK_Km_ATP + s.ADP / p.NDPK_Km_ADP) *
                    (1 + s.NTP / p.NDPK_Km_NTP + s.NDP / p.NDPK_Km_NDP)
                )
            )
        )
    )
    return Rate


def _rate_CK(s, p):
    Rate = (
        (
            (p.CK_Vmax / (p.CK_Km_ATP * p.CK_Km_Creatine)) * (
                (s.ATP * s.Creatine - (1 / p.CK_Keq) * (s.Phosphocreatine * s.ADP)) / (
                    (1 + s.ATP / p.CK_Km_ATP + s.ADP / p.CK_Km_ADP) *
                    (1 + s.Phosphocreatine / p.CK_Km_Phosphocreatine + s.Creatine / p.CK_Km_Creatine)
                )
            )
        )
    )
    return Rate


def _rate_ATPase(s, p):
    Rate = (
        (p.ATPase_Vmax / p.ATPase_Km_ATP) *
            (
                1 / (
                    1 +
                    s.ATP / p.ATPase_Km_ATP +
                    s.ADP / p.ATPase_Km_ADP +
                    s.Phosphate / p.ATPase_Km_Phosphate +
                    (s.ADP / p.ATPase_Km_ADP) * (s.Phosphate / p.ATPase_Km_Phosphate)
                )
            ) *
            (s.ATP - s.ADP * s.Phosphate / p.ATPase_Keq)
    )
    return Rate


_RATE_FUNCTIONS = (_rate_GLUT, _rate_HK1, _rate_GPI, _rate_PFKP, _rate_ALDO,
    _rate_TPI, _rate_GAPDH, _rate_PGK, _rate_PGM, _rate_ENO, _rate_PKM2,
    _rate_LDH, _rate_MCT, _rate_AK, _rate_NDPK, _rate_CK, _rate_ATPase)


def rates(state, parameters):
    """Return seventeen signed M/min rates on the strict declared domain.

    Reversible rates may be negative. Floating overflow, underflow-induced
    singularity and nonfinite results fail explicitly; no rates are clipped.
    No nominal configuration is evaluated implicitly by this API.
    """
    concentrations = _validated(state, STATE_NAMES, 'state')
    constants = _validated(parameters, PARAMETER_NAMES, 'parameters', parameters=True)
    output = {}
    for name, function in zip(RATE_NAMES, _RATE_FUNCTIONS):
        try:
            value = function(concentrations, constants)
        except (ArithmeticError, ValueError) as error:
            raise ValueError('Unrepresentable rate: ' + name) from error
        output[name] = _finite_scalar(value, 'rate.' + name)
    return output


# Integer reaction columns reproduce the literal source RHS. External glucose
# and lactate are clamped reservoirs, so their derivatives are zero here.
_REACTIONS = {
    'GLUT': {'Glucose': 1},
    'HK1': {'Glucose': -1, 'G6P': 1, 'ATP': -1, 'ADP': 1},
    'GPI': {'G6P': -1, 'F6P': 1},
    'PFKP': {'F6P': -1, 'F16BP': 1, 'ATP': -1, 'ADP': 1},
    'ALDO': {'F16BP': -1, 'GAP': 1, 'DHAP': 1},
    'TPI': {'DHAP': -1, 'GAP': 1},
    'GAPDH': {'GAP': -1, 'BPG': 1, 'Phosphate': -1, 'NAD': -1, 'NADH': 1},
    'PGK': {'BPG': -1, 'ThreePG': 1, 'ATP': 1, 'ADP': -1},
    'PGM': {'ThreePG': -1, 'TwoPG': 1},
    'ENO': {'TwoPG': -1, 'PEP': 1},
    'PKM2': {'PEP': -1, 'Pyruvate': 1, 'ATP': 1, 'ADP': -1},
    'LDH': {'Pyruvate': -1, 'Lactate': 1, 'NADH': -1, 'NAD': 1},
    'MCT': {'Lactate': -1},
    'AK': {'ADP': -2, 'ATP': 1, 'AMP': 1},
    'NDPK': {'ATP': -1, 'ADP': 1, 'NTP': 1, 'NDP': -1},
    'CK': {'ATP': -1, 'ADP': 1, 'Phosphocreatine': 1, 'Creatine': -1},
    'ATPase': {'ATP': -1, 'ADP': 1, 'Phosphate': 1},
}
STOICHIOMETRY = tuple(tuple(_REACTIONS[rate].get(state, 0) for rate in RATE_NAMES)
    for state in STATE_NAMES)


def rhs_minutes(state, parameters):
    """Return the 27-state M/min RHS; reject negative solver trial states too."""
    reaction_rates = rates(state, parameters)
    output = {}
    for name, coefficients in zip(STATE_NAMES, STOICHIOMETRY):
        try:
            value = math.fsum(coefficient * reaction_rates[reaction]
                for coefficient, reaction in zip(coefficients, RATE_NAMES) if coefficient)
        except (ArithmeticError, ValueError) as error:
            raise ValueError('Unrepresentable RHS: ' + name) from error
        output[name] = _finite_scalar(value, 'rhs.' + name)
    return output


def rhs_seconds(state, parameters):
    """Uniform clock conversion: dC/dt_seconds = dC/dt_minutes / 60."""
    return {name: value / 60.0 for name, value in rhs_minutes(state, parameters).items()}
