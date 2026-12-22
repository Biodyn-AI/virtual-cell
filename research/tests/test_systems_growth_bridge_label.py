"""Both output receipts must name the same study."""
import ast
from pathlib import Path


def test_output_label():
    for suffix in ('','_score'):
        program = ast.parse(Path('scripts/systems_growth_bridge'+suffix+'.py').read_text())
        labels = [node.value.value for node in ast.walk(program)
                  if isinstance(node,ast.keyword) and node.arg=='study']
        assert labels==[1026]
