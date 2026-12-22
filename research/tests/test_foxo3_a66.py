from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from audit_foxo3_a66 import contrasts


def test_double_normalization_respects_inhibitor_baseline_and_late_inhibitor_only_control():
    values={('WT',t):(8. if t==0 else 4.,0.) for t in (0,15,40,90,180,300)}
    values.update({('A66',t):(4.,0.) for t in (0,15,40,90,180,300)})
    values['A66 no EGF',300] = 2.,0.
    trial=contrasts(values)
    assert trial['mean_40_90_difference_log2']==1.
    assert trial['times'][40]['mean_plus_minus_sd_interval']==pytest.approx([1.,1.])
    assert trial['a66_only_300_vs_0_log2']==-1.
    assert trial['egf_vs_a66_only_at_300_log2']==1.


def test_original_fastq_label_must_confirm_the_same_time_and_condition(tmp_path):
    from audit_foxo3_a66 import original_clocks
    xml=tmp_path/'runs.xml'
    xml.write_text('<EXPERIMENT_PACKAGE_SET><EXPERIMENT_PACKAGE><EXPERIMENT alias="GSM123" accession="SRX12"><STUDY_REF accession="SRP059431"/></EXPERIMENT><RUN accession="SRR123"><SRAFile supertype="Original" filename="MCF10a_A66_t90_rep1.fastq.gz" md5="1234"/></RUN></EXPERIMENT_PACKAGE></EXPERIMENT_PACKAGE_SET>')
    row={'gsm':'GSM123','title':'MCF10a A66_t=90_replicate1'}
    assert original_clocks(xml,[row])[0]['filename']=='MCF10a_A66_t90_rep1.fastq.gz'
    with pytest.raises(ValueError):
        original_clocks(xml,[{'gsm':'GSM123','title':'MCF10a A66_t=40_replicate1'}])
