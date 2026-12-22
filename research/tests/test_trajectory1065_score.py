from scripts import trajectory1065_score as judge


def test_transfer_and_wider_fields_remain_separate():
    prev = ['r'+str(i) for i in range(496)]+['earlier']
    names,parts,groups = judge.roster(prev)
    assert len(parts)==248 and len(names)==745
    assert len(groups['transfer'])==743 and len(groups['wider'])==744
    assert names[groups['transfer'][-1]]=='r495' and names[groups['wider'][-1]]=='earlier'
    assert all(0 not in idx for idx in groups.values())
    assert all(i and j for i,j,w in parts[1:])


def test_decisions_require_both_rosters_and_all_omissions():
    keys = ['transfer','wider','1065.start','1065.constant','1065.no_adapt']
    panels = {p:{k:dict(gain=.02,lower_97_5=.01,omissions=[.01,.04]) for k in keys}
              for p in judge.old.early.PRIMARY}
    assert judge.decision(panels)==(True,True,True)
    panels['GSE69822_coding']['wider']['lower_97_5']=-.001
    assert judge.decision(panels)==(True,False,True)
    panels['Weizmann_modeled']['transfer']['omissions'][0] = 0.
    assert judge.decision(panels)==(False,False,False)
