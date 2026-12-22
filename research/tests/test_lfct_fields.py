import gzip
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_cutoff_removes_future_spots_and_future_edge(tmp_path):
    from lfct_fields import xml_view

    path = tmp_path / "sample.gz"
    spots = "".join(f'<SpotsInFrame frame="{i}"><Spot FRAME="{i}" POSITION_X="1" POSITION_Y="2" ID="{i}" VISIBILITY="1"/></SpotsInFrame>' for i in range(3))
    xml = f'<TrackMate><Model spatialunits="pixel" timeunits="sec"><AllSpots>{spots}</AllSpots><AllTracks><Track TRACK_ID="1"><Edge SPOT_SOURCE_ID="1" SPOT_TARGET_ID="0"/><Edge SPOT_SOURCE_ID="1" SPOT_TARGET_ID="2"/></Track></AllTracks></Model><Settings><ImageData width="10" height="5" nframes="3" pixelwidth="1" pixelheight="1" timeinterval="1"/></Settings></TrackMate>'
    path.write_bytes(gzip.compress(xml.encode()))
    view = xml_view(path, 15., .25)
    assert view["hours"] == [0., .25] and view["counts"] == [1, 1]
    assert view["edges"] == [[0, 1]]
    assert view["spots"] == [[0, 0, 1., 2.], [1, 1, 1., 2.]]
    assert view["area"] == 50.


def test_annotations_count_unlinked_detections_and_cancel_single_replacements():
    from lfct_fields import transitions

    view = {"hours": [0., .25, .5], "counts": [2, 4, 3], "spots": [[0, x, 0, 0] for x in [1, 2]] +
            [[1, x, 0, 0] for x in [3, 4, 5, 6]] + [[2, x, 0, 0] for x in [7, 8, 9]],
            "edges": [[1, 3], [1, 4], [2, 5], [3, 7], [4, 8], [5, 9]]}
    tab = transitions(view)
    assert tab["division"] == [1, 0]
    assert tab["arrivals"] == [1, 0]
    assert tab["ends"] == [0, 1]


def test_calibrate_time_from_real_microscope_clock_with_small_drift():
    from lfct_fields import physical_clock

    meta = {"clocks": [{"hours": 0, "xml_index": 0}, {"hours": 24.001, "xml_index": 96},
                       {"hours": 48.002, "xml_index": 192}]}
    assert physical_clock(meta) == 15.
