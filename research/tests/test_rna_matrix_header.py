"""Header-only access must not depend on, parse or return response values."""

import gzip
import importlib.util
from pathlib import Path

import pytest


spec = importlib.util.spec_from_file_location(
    'inspect_rna_matrix_header', Path(__file__).parents[1] / 'scripts/inspect_rna_matrix_header.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_header_is_independent_of_gene_values():
    header = b'gene\tsample1\tsample2\n'
    for unseen in [b'ENSG_UNSEEN\t999\t123\n', b'not even a valid numeric row\n']:
        assert module.matrix_header(gzip.compress(header + unseen)) == (
            header, ['gene', 'sample1', 'sample2'])


@pytest.mark.parametrize('payload', [b'', b'gene\tsample', b'gene\n', b'x'*16385+b'\n'])
def test_invalid_or_unterminated_header_fails(payload):
    with pytest.raises((ValueError, EOFError)):
        module.matrix_header(gzip.compress(payload))


def test_header_does_not_require_gzip_footer_or_following_rows():
    payload = gzip.compress(b'gene\tsample\n' + b'UNINSPECTED\t1\n'*10000)
    assert module.matrix_header(payload[:-8])[1] == ['gene', 'sample']
