"""The fixture lookup reads only names/ZIP metadata, not workbook payloads."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import vhcell

ROOT = Path(vhcell.__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location('isosplicer_fixture_index', ROOT/'scripts/inspect_isosplicer_fixture_index.py')
index = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(index)


def entry(name):
    return SimpleNamespace(filename=name, compress_size=12, file_size=20, CRC=1,
                           compress_type=8, header_offset=50, flag_bits=0)


def test_exact_gene_and_parameter_workbooks_selected_as_metadata_only():
    names = ['isosplicer_code_and_data/Genome/SRSF6.xlsx',
             'isosplicer_code_and_data/Code/isosplicer/publication_simulations/params_SRSF6_MCF7_Phos_Norm/parameters_12.xlsx',
             'isosplicer_code_and_data/Code/isosplicer/isosplicer.yml']
    assert [item['name'] for item in index.select_members([entry(name) for name in names])] == names


def test_trajectories_unrelated_workbooks_and_partial_gene_names_excluded():
    excluded = ['Data/SRSF6.lm', 'Data/SRSF6_analysis.xlsx', 'Genome/SRSF6P1.xlsx',
                'Code/params_SRSF5/parameters_1.xlsx', 'Genome/PTEN.xlsx']
    assert index.select_members([entry(name) for name in excluded]) == []
