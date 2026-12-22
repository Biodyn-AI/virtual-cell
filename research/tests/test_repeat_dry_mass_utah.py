import numpy as np
from repeat_dry_mass_utah import closest_native, control_background, named_well


def test_exact_ties_resolve_to_earlier_and_use_only_native_observations():
    # 20-minute native imaging gives a tie at 30 and 90 minutes.
    times = np.arange(14, dtype=float) / 3
    assert closest_native(times, (0, 0.5, 1, 1.5, 2)) == [0, 1, 3, 4, 6]
    assert closest_native(times, (4,)) == [12]
    assert closest_native(times[:5], (0, 0.5, 1, 1.5, 2)) is None
    assert closest_native(np.array([0, 0.99]), (0, 0.5)) is None


def test_nearer_observed_frame_beats_earlier_tie_rule():
    assert closest_native(np.array([0, 0.33, 0.661, 1]), (0, 0.5, 1)) == [0, 2, 3]


def test_original_s_bend_plate_coordinates_and_distinct_control_identities():
    assert named_well(1) == ("A1", "A1/position_1")
    assert named_well(72) == ("H1", "H1/position_9")
    assert named_well(73) == ("H2", "H2/position_1")
    assert named_well(144) == ("A2", "A2/position_9")
    assert control_background("A", 1) == "ethanol"
    assert control_background("B", 1) == "untreated"
    assert control_background("B", 2) == "DMSO"


def test_centroid_links_ignore_mass_and_require_reciprocal_unique_neighbors():
    from repeat_dry_mass_utah_release import reciprocal_links

    old = np.array([[0, 0], [10, 0], [20, 0], [60, 0]])
    new = np.array([[1, 0], [9, 0], [19, 0], [21, 0], [120, 0]])
    # The third original cell is exactly between two new cells. The fourth
    # cell does not have a reciprocal neighbor within the physical bound.
    assert reciprocal_links(old, new) == {0: 0, 1: 1}


def test_held_collection_hides_four_hours_and_retains_short_track():
    from repeat_dry_mass_utah import collect_ids

    info = {"date": "2021-02-23", "panel": "B", "run": 2}
    # A two-hour track is enrolled even when the four-hour data do not exist.
    t = np.arange(7) / 3
    meta = np.column_stack(
        (np.arange(7), t, np.ones(7), np.ones(7), np.arange(1, 8), np.ones(7))
    )
    short = collect_ids(meta, info, False)
    assert len(short) == 1 and short[0][2] is None
    t = np.arange(15) / 3
    longer = np.column_stack(
        (np.arange(15), t, np.ones(15), np.ones(15), np.arange(1, 16), np.ones(15))
    )
    assert collect_ids(longer, info, False) == short
    assert collect_ids(longer, info, True)[0][2] == 12


def test_geometric_continuation_can_disagree_with_native_id_without_mass():
    from repeat_dry_mass_utah import collect_ids
    from repeat_dry_mass_utah_release import endpoints_for_field

    info = {"date": "2021-02-23", "panel": "B", "run": 2}
    records, positions = [], []
    for frame in range(13):
        for slot in (0, 1):
            # For the last three frames the source identities are exchanged.
            track = (slot if frame < 10 else 1 - slot) + 1
            records.append([len(records), frame / 3, track, 1, frame + 1, 1])
            positions.append([10 * slot, 0])
    meta = np.array(sorted(records, key=lambda r: (r[2], r[1])), float)
    issued = {row["native_track"]: row for row, _, _ in collect_ids(meta, info, False)}
    indices = endpoints_for_field(meta, np.array(positions).T, issued)
    assert indices[issued[1]["track_id"]] == (25, 24)
    assert indices[issued[2]["track_id"]] == (24, 25)


def test_independent_compressed_raw_reconstruction_ignores_prospective_mass(tmp_path):
    import zlib

    from repeat_dry_mass_utah_remote import fetch_remote, point_signature, summarized

    n = 13
    matrix = np.zeros((12, n), dtype="<f8")
    matrix[2] = np.arange(n) + 100
    matrix[3] = np.arange(n) / 3
    matrix[4] = 1
    matrix[7] = 3
    matrix[8] = np.arange(n) + 1
    matrix[10] = 2
    path = tmp_path / "table.bin"
    for altered_future in [666, -4]:
        matrix[2, -1] = altered_future
        packed = zlib.compress(matrix.tobytes(order="C"))
        path.write_bytes(b"012345" + packed)
        actual = fetch_remote(
            {"width": n, "rows": n, "offsets": [[6, len(packed)]]}, path.as_uri(), False
        )
        ids = [0, 1, 3, 4, 6]
        expected = summarized(
            {(3, 1): point_signature(3, 1, 1, 2, matrix[3, ids], matrix[2, ids], None)}
        )
        assert actual == expected


def test_matlab_hdf5_user_block_is_included_in_remote_byte_offsets(tmp_path):
    import gzip
    import json

    import h5py
    from repeat_dry_mass_utah_remote import fetch_remote, write_layout

    path = tmp_path / "source.mat"
    m = np.zeros((12, 14), dtype="<f8")
    m[2] = 100
    m[3] = np.arange(14) / 3
    m[4] = 1
    m[7] = 3
    m[8] = np.arange(14) + 1
    m[10] = 2
    with h5py.File(path, "w", userblock_size=512) as h:
        h.create_dataset("tracks", data=m, chunks=(12, 7), compression="gzip")
    packed = tmp_path / "layout.json.gz"
    write_layout(path, packed)
    with gzip.open(packed, "rt") as s:
        layout = json.load(s)
    assert fetch_remote(layout, path.as_uri(), False)["enrolled"] == 1


def test_bounded_source_index_matches_the_hdf5_library(tmp_path):
    import gzip
    import hashlib
    import json

    import h5py
    from repeat_dry_mass_utah_http import layout_from_publisher
    from repeat_dry_mass_utah_remote import write_layout

    original = tmp_path / "source.mat"
    with h5py.File(original, "w", userblock_size=512) as h:
        h.create_dataset(
            "tracks",
            data=np.arange(3600, dtype="<f8").reshape(12, 300),
            chunks=(12, 50),
            compression="gzip",
        )
    direct = tmp_path / "local.gz"
    net = tmp_path / "net.gz"
    write_layout(original, direct)
    content = original.read_bytes()
    layout_from_publisher(
        {
            "download_url": original.as_uri(),
            "size": len(content),
            "computed_md5": hashlib.md5(content).hexdigest(),
            "name": original.name,
        },
        net,
    )
    assert json.loads(gzip.decompress(net.read_bytes())) == json.loads(
        gzip.decompress(direct.read_bytes())
    )


def test_native_clock_sidecars_use_camera_time_and_preserve_missing_frames(tmp_path):
    import h5py
    from repeat_dry_mass_clocks import clock_row, utah_clock_map

    source = tmp_path / "a.mat"
    with h5py.File(source, "w") as h:
        h["Loc_stored"] = [[1], [1], [2], [2]]
        h["ii_stored"] = [[5, 11, 5, 11]]
        h["t_stored"] = [[6.20, 8.205, 6.21, 8.210]]
    with h5py.File(source) as h:
        clocks = utah_clock_map(h)
    assert clocks[1][2] == {5: 6.2, 11: 8.205}
    row = {
        "track_id": "a",
        "site": "Utah",
        "acquisition": "x",
        "date": "d",
        "well": "A1",
        "field": "f",
        "time4": 2.005,
    }
    out = clock_row(row, 5, 11, 6.2, 8.205, "native")
    assert out["final_early_hours"] == 8.205
    assert out["first_frame"] == 5
