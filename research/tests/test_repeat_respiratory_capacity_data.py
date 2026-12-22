from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_capacity_uses_first_uncoupler_measurements_on_the_physical_clock():
    from repeat_respiratory_capacity_data import capacity_cycles

    assert capacity_cycles(
        [
            "Calibration",
            "Initial Measurement",
            "Baseline",
            "Oligo",
            "FCCP",
            "FCCP Decline",
        ],
        [0, 1, 10, 3, 3, 11],
    ) == ((12, 13, 14), (15, 16, 17))
    assert capacity_cycles(["Baseline", "Oligomycin", "FCCP"], [3, 5, 4]) == (
        (4, 5, 6),
        (9, 10, 11),
    )
    assert (
        capacity_cycles(["Baseline", "Oligomycin", "Recovery", "FCCP"], [3, 3, 3, 3])
        is None
    )


def test_original_reader_never_decodes_a_sealed_next_phase():
    from repeat_respiratory_capacity_data import munich_cycles

    class Row(dict):
        def __getitem__(self, key):
            if key == "OCR" and self["well"] == "B01" and self["Interval"] == "Int3":
                raise AssertionError("Forecast-stage reader touched a held target")
            return super().__getitem__(key)

    physical = [
        Row(plate_id="p", well=w, Interval=s, Treat=t, time=str(i), OCR="12")
        for w in ("A01", "B01")
        for i, s, t in [(4, "Int2", "OLIGOMYCIN"), (7, "Int3", "FCCP")]
    ]
    roles = {"Munich/p/A01": "calibration", "Munich/p/B01": "held"}
    got = munich_cycles(physical, roles, "early")
    assert set(got["Munich/p/A01"]) == {4, 7}
    assert set(got["Munich/p/B01"]) == {4}


def test_explicit_culture_reagent_takes_precedence_over_the_plate_template():
    from repeat_respiratory_capacity_data import challenge_evidence

    def entry(stage, culture, central):
        return {
            "stage": stage,
            "groups": {"A": [{"ReagentName": x} for x in culture]},
            "plate": [{"ReagentName": central}],
        }

    assert (
        challenge_evidence(
            [
                [
                    entry("oligo", ["Oligomycin"], "Oligomycin"),
                    entry("fccp", ["vehicle"], "FCCP"),
                ]
            ],
            "A",
        )
        == "conflicting_reagent"
    )
    assert (
        challenge_evidence(
            [[entry("oligo", [], "Oligomycin"), entry("fccp", ["FCCP"], "FCCP")]], "A"
        )
        == "includes_plate_strategy"
    )
    assert challenge_evidence([], "A") == "named_stages_only"
