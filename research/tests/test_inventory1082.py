from scripts.inventory1082 import families


def test_transitive_sample_overlap_and_controls():
    records=[dict(geo_id=k,ctrl_ids=[a],pert_ids=[b]) for k,a,b in [
        ('a','1','2'),('d','5','6'),('c','3','4'),('b','2','3')]]
    mapping,shared=families(records)
    assert mapping=={'a':'a','b':'a','c':'a','d':'d'}
    assert shared==2
