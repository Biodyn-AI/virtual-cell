from datetime import datetime, timedelta

from repeat_area_nuclei_history import series, matched_windows


def test_match_original_instrument_timestamps_and_keep_dose_controls_only():
    start = datetime(2021, 5, 6, 9)

    def rows(metric):
        return [
            ("Vessel Name: date_test",),
            ("Metric: " + metric,),
            (
                "Date Time",
                "Elapsed",
                "0.1% DMSO (A1)",
                "0.1% DMSO (A1) (Std Dev Img)",
                "Drug X (A2)",
            ),
        ] + [
            (start + timedelta(hours=h), h, h + 2, 5, 1000) for h in (0, 12, 24, 36, 42)
        ]

    n = series(rows("Nucleus Count (Per Image)"), "count")
    a = series(rows("Phase Confluence (%)"), "area")
    matches = matched_windows(n, a, "Ector", "U2OS", {("other", "20210505")})
    assert len(matches) == 1
    assert (matches[0]["date"], matches[0]["well"], matches[0]["count42"]) == (
        "20210506",
        "A1",
        44,
    )
    assert len(matched_windows(n, a, "Ector", "U2OS", {("date_test", "20210506")})) == 0
    # Future phase values are outside the prediction task even in development.
    del a["observations"]["0.1% DMSO (A1)"][42]
    assert len(matched_windows(n, a, "Ector", "U2OS", set())) == 1
    a["observations"]["0.1% DMSO (A1)"][36] = (start, 38)
    assert not matched_windows(n, a, "Ector", "U2OS", set())


def test_held_case_excludes_entire_original_date_or_vessel():
    start = datetime(2021, 1, 1)
    rows = [("Vessel Name: training",), ("Date Time", "Elapsed", "DMSO (B3)")]
    rows += [(start + timedelta(hours=h), h, 10) for h in (0, 12, 24, 36, 42)]
    n = series(rows, "count")
    a = series(rows, "area")
    assert not matched_windows(n, a, "Gutu", "U2OS", {("test", "20210101")})
    assert not matched_windows(n, a, "Gutu", "U2OS", {("training", "20220607")})
