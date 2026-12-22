from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))


def test_witnessed_daughters_observed_division_and_loss_at_exact_landmark():
    from sister_clock_birth_cohorts import daughters, status

    # Parent splits at frame 1. Daughters A and B are both observed at age one
    # frame. At age two A splits and B has no valid next-frame continuation.
    view = {"counts":[1,2,2,2,2],"spots":[[0,1],[1,2],[1,3],[2,4],[2,5],
                                        [3,6],[3,7],[4,8],[4,9]],
            "edges":[[1,2],[1,3],[2,4],[3,5],[4,6],[4,7],[6,8],[7,9]]}
    tracks = daughters(view)
    by_first = {row["first_spot"]: row for row in tracks}
    assert len(tracks)==4
    assert status(by_first[2],1)=="visible_undivided"
    assert status(by_first[3],1)=="visible_undivided"
    assert status(by_first[2],2)=="division"
    assert status(by_first[3],2)=="unresolved_loss"
    assert status(by_first[6],1)=="visible_undivided"
    assert status(by_first[6],2)=="short_followup"


def test_gap_or_merged_child_does_not_create_a_known_birth():
    from sister_clock_birth_cohorts import daughters

    view={"counts":[2,2,1],"spots":[[0,1],[0,2],[1,3],[1,4],[2,5]],
          "edges":[[1,3],[1,4],[2,4],[2,5],[3,5],[4,5]]}
    assert daughters(view)==[]


def test_matched_cohort_boundaries_and_conditional_denominator():
    from sister_clock_birth_cohorts import cohort

    def record(birth, event, age):
        return {"birth":birth,"event":event,"last_or_event":birth+age}
    examples={"A":[record(0,"division",72),record(20,"division",75),record(30,"unresolved_loss",60),
                   record(95,"last_frame",150),record(96,"division",2)],"B":[]}
    out=cohort(examples,0,96,[48,72,96])
    assert out["daughters"]==4
    assert out["eligible_wells"]==1
    assert out["landmarks"]["18"]["counts"]=={"division":1,"unresolved_loss":1,"visible_undivided":2}
    assert out["subsequent"]["18_to_24"]["counts"]=={"division":1,"unresolved_loss":0,"visible_undivided":1}
