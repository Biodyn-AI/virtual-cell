import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_family_exclusion_follows_alias_and_then_patient_relationships():
    from pancrispr_reserve import linked_models

    metadata = {
        "a": {("alias", "first")},
        "b": {("alias", "first"), ("patient", "second")},
        "c": {("patient", "second")},
        "d": {("alias", "other")},
    }
    assert linked_models({"a"}, metadata) == {"a", "b", "c"}
