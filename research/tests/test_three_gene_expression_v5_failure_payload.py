"""Failed nonfinite diagnostics must not erase the worker's JSON summary."""
import importlib.util
import json
import math
from pathlib import Path
import pytest

spec=importlib.util.spec_from_file_location('expression_v5_payload',Path(__file__).parents[1]/'scripts/run_three_gene_expression_v5.py')
worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)


@pytest.mark.parametrize('value,label',[(math.nan,'nan'),(math.inf,'inf'),(-math.inf,'-inf')])
def test_nonfinite_failed_metrics_stay_explicit_and_json_safe(value,label):
    errors={'RNA_decay':value,'finite':.25};pool={'passed':False,'maximum_violation_mol':value,'optional':None}
    with pytest.raises(worker.SourceAssessmentError) as caught:
        worker.require_assessment(errors,pool)
    report=caught.value.assessment
    assert report['maximum_normalized_errors']['RNA_decay']==label
    assert report['SPRY2_pool']['maximum_violation_mol']==label
    assert report['maximum_normalized_errors']['finite']==.25
    assert report['SPRY2_pool']['passed'] is False and report['SPRY2_pool']['optional'] is None
    assert json.loads(json.dumps(report,allow_nan=False))==report
    assert not math.isfinite(errors['RNA_decay']) and not math.isfinite(pool['maximum_violation_mol'])
