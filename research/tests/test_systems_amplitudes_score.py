import numpy as np
import pytest
from scripts.systems_amplitudes_score import scopes, augment, check_release, NOMINEE, MODELS


def test_removing_extra_annotations_preserves_the_registered_set():
    historical = ['old','pulse_response','pulse_recovery','cov_transfer']
    labels = historical+['training_'+str(i) for i in range(68)]+['fusion_'+str(i) for i in range(16)]
    x = np.arange(len(labels)*6).reshape(len(labels),2,3)
    y = np.arange(16*6).reshape(16,2,3)
    names,pred = augment(labels,x,MODELS,y)
    assert len(names)==len(labels)+16+13
    np.testing.assert_array_equal(pred[names.index('size_150_pulse_recovery')],1.5*x[2])
    np.testing.assert_array_equal(pred[names.index('size_25_amp_recurrent')],.25*y[0])
    sets = scopes('Kiselev',names)
    assert sets['expanded']==names
    assert sets['family']==MODELS
    assert sets['matched']==labels[1:-16]+MODELS
    assert len(sets['matched'])==87 and NOMINEE in sets['family']
    assert scopes('Manchester_finite',names)=={'expanded':names}
    with pytest.raises(ValueError):
        augment(labels,x,MODELS[::-1],y)
    with pytest.raises(ValueError):
        augment(labels,x,MODELS,y[:13])


def test_reject_recipient_and_model_changes():
    base = dict(receiver='lab',sources=['other'],held=['a'],outputs={'a':'old'},
                input='v',upstream='h',auxiliary={'series':'W'},references='R',
                manchester=None,manchester_array=None,count_source=None,design='d')
    record = dict(base,outputs={'a':'new'},nominee=NOMINEE,models=MODELS)
    check_release(record,base)
    for wrong in (dict(receiver='other'),dict(sources=['a']),dict(models=MODELS[:-1]),
                  dict(nominee=MODELS[-1]),dict(manchester_array='nt1'),dict(outputs={})):
        with pytest.raises(ValueError):
            check_release(dict(record,**wrong),base)
