from hashlib import sha256
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytest.importorskip('libsbml')


@pytest.mark.parametrize('profile,expected',[
    ('flat90-precursor','94cef9f03640871fa42837e250734f3535a4fb6d6aae161fe755943485bff439'),
    ('flat90-synthesis','51100a5e0a19857962bf19d87dbcacd5309d2b7d732a574151d8c3c4b7cec455'),
    ('flat90-foxo3','df472eb2449ff32926caa7080b933eb10ff15f88583bf69b242b78a3366d5de2'),
    ('flat90-foxo3-turnover','f61b7dd423d21989d6d26334685cb26302a04c17314a024fa80ef65212cc33a9'),
])
def test_research_cli_exports_exact_frozen_kinetics_model(profile,expected,tmp_path):
    if not (ROOT/'data/sparced/jupyter_notebooks/SPARCEDo4a_v1.xml').is_file():
        pytest.skip('Full model is stored on the remote server')
    target = tmp_path/'model.xml'
    subprocess.run([sys.executable,str(ROOT/'scripts/simulate_mcf10a.py'),
                    '--rna-regulation',profile,'--export-sbml',str(target)],check=True)
    assert sha256(target.read_bytes()).hexdigest()==expected
