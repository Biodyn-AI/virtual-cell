from repeat_p21_crosslab_ordering import donor_selection


def test_receiving_methods_cannot_select_their_own_winner():
    scores={'A':{'x':.0,'y':1.},'B':{'x':.4,'y':.2},'C':{'x':.2,'y':.1}}
    winner=donor_selection(scores,'A');scores['A']={'x':90.,'y':-90.}
    assert winner==donor_selection(scores,'A')=='x'
