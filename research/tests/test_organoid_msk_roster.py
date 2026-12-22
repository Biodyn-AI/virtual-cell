import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from organoid_msk_prostate import FIT, STUDY, identify_prior_donors


def sources(root):
    analyses=root/'analyses'
    def arrays(folder,**fields):
        path=analyses/folder
        path.parent.mkdir(parents=True,exist_ok=True)
        np.savez(path,**fields)
    arrays(STUDY+'/query.npz',ids=['MSK-PCa1','MSK-PCa2'])
    arrays(FIT+'/training.npz',cal_models=['ACH-related'],ids=['ACH-related'])
    arrays('2026-11-30-organoid-assay/queries.npz',ids=['ACH-related','ACH-more'])
    arrays('2026-11-30-organoid-assay/priors.npz',line_ids=['ACH-different'])
    arrays('2026-12-05-organoid-trplet/train.npz',lines=['ACH-different'])
    adh=analyses/'2026-12-05-organoid-adherent-transfer/roster.csv'
    adh.parent.mkdir();adh.write_text('ModelID\nACH-different\n')
    src=root/'source-archives/2026-12-05-broad-organoid-cohort-metadata/depmap_model_metadata.json'
    src.parent.mkdir(parents=True)
    records=[dict(ModelID='ACH-new',CellLineName='MSK-PCa1',PatientID='P1'),
             dict(ModelID='ACH-related',CellLineName='Other-name',PatientID='P1'),
             dict(ModelID='ACH-different',CellLineName='Unrelated',PatientID='P9')]
    src.write_text(json.dumps(pd.DataFrame(records).set_index('ModelID',drop=False).to_dict()))
    return analyses/STUDY


def test_clean_recovery_materializes_exact_canonical_roster_and_patient_aliases(tmp_path):
    study=sources(tmp_path)
    expected=(b'id,ModelID,PatientID,KnownBroadModel,Dome94,Cal36,Adherent14,Training1046,Trplet1121\n'
              b'MSK-PCa1,ACH-new,P1,True,True,True,False,False,False\n'
              b'MSK-PCa2,,,False,False,False,False,False,False\n')
    identify_prior_donors(tmp_path)
    assert (study/'donor_metadata.csv').read_bytes()==expected
    audited=(study/'audited_donor_metadata.csv').read_bytes()
    assert audited.startswith(b'id,ModelID,PatientID,KnownBroadModel,Cal36,Dome94,Training1046,Trplet1121,Adherent14\n')
    identify_prior_donors(tmp_path)
    assert (study/'donor_metadata.csv').read_bytes()==expected
    assert (study/'audited_donor_metadata.csv').read_bytes()==audited


@pytest.mark.parametrize('bad_name',['donor_metadata.csv','audited_donor_metadata.csv'])
def test_frozen_conflict_preserves_both_rosters(tmp_path,bad_name):
    study=sources(tmp_path)
    existing=study/bad_name
    existing.write_bytes(b'changed frozen roster\n')
    with pytest.raises(ValueError,match='rozen'):
        identify_prior_donors(tmp_path)
    assert existing.read_bytes()==b'changed frozen roster\n'
    assert len(list(study.glob('*.csv')))==1
