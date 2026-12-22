from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from score_osm_native_proteins import qualified_tmt


def test_ambiguous_or_weak_protein_groups_do_not_score():
    peak=dict(Index="G",NumberPSM="3",ProteinID="P12345",osm_24hr="3",pbs_24hr="1.5")
    assert qualified_tmt([peak],"osm","pbs",24)==1
    assert qualified_tmt([peak,peak],"osm","pbs",24) is None
    assert qualified_tmt([dict(peak,ProteinID="P12345;Q12345")],"osm","pbs",24) is None
    assert qualified_tmt([dict(peak,NumberPSM="2")],"osm","pbs",24) is None
    assert qualified_tmt([dict(peak,osm_24hr="0")],"osm","pbs",24) is None
