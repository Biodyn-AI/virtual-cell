import io

from repeat_native_growth_chapel_xml import frames


def test_native_trackmate_counts_all_spots_including_unlinked_and_filtered_objects():
    xml = b'<TrackMate><Model><AllSpots><SpotsInFrame frame="0"><Spot ID="7" visibility="0"/><Spot ID="8"/><Spot ID="9"/></SpotsInFrame><SpotsInFrame frame="1"><Spot ID="112"/></SpotsInFrame><SpotsInFrame frame="2"><Spot ID="17"/><Spot ID="19"/></SpotsInFrame></AllSpots></Model></TrackMate>'
    assert list(frames(io.BytesIO(xml), {0, 2})) == [(0, 3), (2, 2)]
