from scripts import trajectory1067_score as judge


def test_transfer_and_wider_fields_remain_separate():
    prev = ['r'+str(i) for i in range(744)]+['earlier']
    names,parts,groups = judge.roster(prev)
    assert len(parts)==248 and len(names)==993
    assert len(groups['transfer'])==991 and len(groups['wider'])==992
    assert names[groups['transfer'][-1]]=='r743' and names[groups['wider'][-1]]=='earlier'
    assert len(groups['previous'])==744 and list(groups['calibrated'])==[248]
    assert all(0 not in idx for idx in groups.values())
    assert all(i and j for i,j,w in parts[1:])


def test_decisions_require_both_rosters_and_all_omissions():
    keys = ['transfer','wider','1067.fallback','1067.magnitude','1067.sign']
    panels = {p:{k:dict(gain=.02,lower_97_5=.01,omissions=[.01,.04]) for k in keys}
              for p in judge.old.early.PRIMARY}
    assert judge.decision(panels)==(True,True,True)
    panels['GSE69822_coding']['wider']['lower_97_5']=-.001
    assert judge.decision(panels)==(True,False,True)
    panels['Weizmann_modeled']['transfer']['omissions'][0] = 0.
    assert judge.decision(panels)==(False,False,False)
