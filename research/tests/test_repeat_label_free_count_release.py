import json

import pytest
from repeat_label_free_count_issue import digest
from repeat_label_free_count_release import approve_release, xml_reference_counts


def test_held_inputs_require_authenticated_complete_joint(tmp_path):
    n = tmp_path / "source_roster.json"
    n.write_text("[]")
    p = tmp_path / "f47_joint_numeric_seal.json"
    with pytest.raises(FileNotFoundError):
        approve_release(tmp_path)
    record = {
        "source_roster": digest(n),
        "primary_bank": "native",
        "nominee": "coupled/foo",
        "files": {"source_roster.json": digest(n)},
        "nominees": {"native": "coupled/foo"},
    }
    p.write_text(json.dumps(record))
    with pytest.raises(ValueError):
        approve_release(tmp_path)
    path = tmp_path / "stages/native/seal.json"
    path.parent.mkdir(parents=True)
    path.write_text("{}")
    record["files"][str(path.relative_to(tmp_path))] = digest(path)
    p.write_text(json.dumps(record))
    with pytest.raises(ValueError):
        approve_release(tmp_path)


def test_separate_experts_and_union_are_counted_without_cell_type_filter():
    def source(n):
        return (
            b"<annotation>" + n * b"<object><name>U</name></object>" + b"</annotation>"
        )

    assert xml_reference_counts(
        {"reference": source(3), "reader1": source(1), "reader2": source(2)}
    ) == {"count": 3, "reader1": 1, "reader2": 2}
    with pytest.raises(ValueError):
        xml_reference_counts({"reference": source(3)})
