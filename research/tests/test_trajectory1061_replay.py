"""Regression for a shadowed 1053 verifier reference in the original driver."""
from scripts import trajectory1061_replay as runner
from scripts import trajectory1061_score as score


def test_replay_names_have_the_same_order_as_the_score():
    labels = ['zero','1022.coupled','toy']
    assert runner.names_from(labels)==score.roster(labels)[0]
