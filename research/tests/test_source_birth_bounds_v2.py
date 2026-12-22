"""Manufactured artifact contracts only; no captured source or anchor reads."""
import importlib.util
import io
import json
import os
from pathlib import Path
from fractions import Fraction as F

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("source_birth_bound_fixture", ROOT/"scripts/derive_source_birth_bounds_v2.py")
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)


def fixture():
    species = [name for i in range(81) for name in (f"ag_G{i}", f"ig_G{i}", f"m_G{i}")]
    species += ["EIF4E"]
    species += [f"unused_{i}" for i in range(1196-len(species))]
    events8 = [{"name": f"old{i}"} for i in range(8)]
    species += ["cumulative_"+e["name"]+"_birth_reference" for e in events8]
    raw = np.zeros(1204, dtype="<f8"); raw[:243] = np.tile([0.1, 0.3, 0.2], 81); raw[243] = 2.
    scales = np.full(1204, 0.7, dtype="<f8")
    q0 = raw*scales; entry = q0/scales
    one = {"constructor_C0": raw, "scales": scales, "solver_Q0": q0, "entry_C0": entry}
    arrays = {case: {k: v.copy() for k, v in one.items()} for case in worker.CASES}
    rows=[];events=[]
    for i in range(81):
        params = {}
        for key, value in dict(kon="0.0005", koff="0.005", alpha="0.1", beta="0.1", decay="0.02", kappa="0.03", eif4e_Km="100").items():
            params[key] = {"id": f"{key}_{i}", "literal": value, "fraction": str(F(value))}
        rows.append({"index": i+1, "gene": f"G{i}", "product": f"P{i}",
            "species": {"active": f"ag_G{i}", "inactive": f"ig_G{i}", "RNA": f"m_G{i}", "EIF4E": "EIF4E"},
            "parameters": params, "volume": {"id": "Cytoplasm", "literal": "5.25e-12", "fraction": str(F("5.25e-12"))},
            "transcription": {"family": "literal_zero_factor" if i==0 else "single_hill4",
                "induced_term_upper_fraction": "0" if i==0 else str(F("0.1")), "hill_terms": []}})
        for kind, reaction, product in [("RNA", "vTC", f"m_G{i}"), ("protein", "vTL", f"P{i}")]:
            events.append({"name": f"G{i}_{kind}", "gene": f"G{i}", "reaction": reaction+str(i+1), "product": product})
    structure = {"schema": "source_birth_structure_v2", "passed": True, "rows": rows}
    return arrays, species, events8, structure, events


def plan_fixture():
    return {**worker.profile_contract(), "status": "DRAFT", "metadata_contract_sha256": "a"*64,
        "input_sha256": dict.fromkeys(worker.INPUTS, "b"*64), "phase_files": list(worker.PHASE_FILES), "approval_sha256": {}}


def test_import_profile_and_draft_validation_are_lazy(monkeypatch):
    def forbidden(*args, **kwargs): raise AssertionError("Actual source/private activation forbidden")
    monkeypatch.setattr(worker, "contracts", forbidden)
    monkeypatch.setattr(worker, "authenticate_private", forbidden)
    worker.require_plan(plan_fixture(), frozen=False)
    with pytest.raises(ValueError): worker.require_plan(plan_fixture())


def test_profile_requires_exact_complete_paths_and_metadata_binding():
    for mutate in (lambda p:p.update(metadata_contract_sha256="bad"), lambda p:p["phase_files"].pop(),
                   lambda p:p["input_sha256"].pop(worker.INPUTS[0])):
        p=plan_fixture();mutate(p)
        with pytest.raises(ValueError): worker.require_plan(p, frozen=False)


def test_binary_coefficients_preserve_literal_and_nominal_records():
    record={"id":"a", "literal":"0.1", "fraction":"1/10"}
    assert worker.binary_coefficient(record) == F.from_float(0.1) != F(1,10)
    assert record=={"id":"a", "literal":"0.1", "fraction":"1/10"}
    with pytest.raises(ValueError): worker.binary_coefficient({**record,"fraction":"1/9"})
    with pytest.raises(ValueError): worker.binary_coefficient({"id":"a","literal":"1e400","fraction":str(F(10**400))})


def test_runtime_constant_digest_matches_prior_readback_serialization():
    xml=b'<sbml><model><listOfParameters><parameter id="p" value="0.1" constant="true"/></listOfParameters><listOfCompartments><compartment id="Cytoplasm" size="0.7" constant="true"/></listOfCompartments></model></sbml>'
    import hashlib
    body=json.dumps([["parameter","p",0.1],["compartment","Cytoplasm",0.7]],separators=(",",":"),allow_nan=False).encode()
    assert worker.runtime_constant_contract(xml)=={"parameter_count":1,"compartment_count":1,
        "ordered_runtime_constants_sha256":hashlib.sha256(body).hexdigest(),"passed":True}
    with pytest.raises(ValueError): worker.runtime_constant_contract(xml.replace(b'constant="true"',b'constant="false"',1))


def test_four_anchor_arrays_reproduce_actual_encode_decode_and_both_cases():
    arrays,species,events8,_,_=fixture()
    answer=worker.validate_anchors(arrays,species,events8)
    assert answer.shape==(1204,) and answer.tobytes()==arrays[worker.CASES[0]]["entry_C0"].tobytes()
    assert answer is not arrays[worker.CASES[0]]["entry_C0"]


@pytest.mark.parametrize("change", ["Q0", "entry", "case", "order", "scale", "complex", "counter", "nonfinite"])
def test_anchor_substitution_rounding_order_and_domain_fail_closed(change):
    arrays,species,events8,_,_=fixture();one=arrays[worker.CASES[0]]
    if change=="Q0":one["solver_Q0"][0]=np.nextafter(one["solver_Q0"][0],np.inf)
    elif change=="entry":one["entry_C0"][0]=one["constructor_C0"][0]
    elif change=="case":arrays[worker.CASES[1]]["constructor_C0"][0]=0.2
    elif change=="order":species[-1]="wrong"
    elif change=="scale":one["scales"][0]=0
    elif change=="complex":one["entry_C0"]=one["entry_C0"].astype(complex)
    elif change=="counter":one["constructor_C0"][-1]=-0.
    elif change=="nonfinite":one["entry_C0"][0]=np.nan
    with pytest.raises(ValueError):worker.validate_anchors(arrays,species,events8)


def test_exact81_bound_rows_and162_outward_vector_preserve_effective_beta():
    arrays,species,events8,structure,events=fixture();entry=worker.validate_anchors(arrays,species,events8)
    result=worker.instantiate_bounds(entry,species,structure,events)
    assert len(result["rows"])==81 and len(result["outward_upper_mol_s"])==162
    assert result["event_order"]==[e["name"]for e in events]
    columns=result["columns"];by={r[columns.index("gene")]:dict(zip(columns,r))for r in result["rows"]}
    A=F.from_float(float(entry[0]));I=F.from_float(float(entry[1]));kon=F.from_float(0.0005);koff=F.from_float(0.005)
    expected_A=max(A,kon*(A+I)/(kon+koff))
    assert F(by["G0"]["A"])==expected_A and F(by["G0"]["B"])==expected_A*F.from_float(0.1)
    assert F(by["G1"]["B"])==expected_A*(2*F.from_float(0.1))
    assert structure["rows"][0]["parameters"]["beta"]["literal"]=="0.1"
    for i,row in enumerate(result["rows"]):
        r=dict(zip(columns,row))
        for j,key in enumerate(("TC","TL")):
            upper=result["outward_upper_mol_s"][2*i+j];exact=F(r[key])
            assert F.from_float(upper)>=exact
            if exact>0:assert F.from_float(np.nextafter(upper,-np.inf))<exact
    assert len(worker.encoded(result))<worker.RESULT_CAP


@pytest.mark.parametrize("change", ["RNAnegative", "EIFnegative", "identity", "family", "underflow_decay", "complex_entry"])
def test_selected_entry_domain_source_identity_and_binary_denominators(change):
    arrays,species,events8,structure,events=fixture();entry=worker.validate_anchors(arrays,species,events8)
    if change=="RNAnegative":entry[2]=-1e-90
    elif change=="EIFnegative":entry[species.index("EIF4E")]=-200
    elif change=="identity":events[1]["product"]="other"
    elif change=="family":structure["rows"][0]["transcription"]["family"]="unknown"
    elif change=="underflow_decay":structure["rows"][0]["parameters"]["decay"]={"id":"d","literal":"1e-400","fraction":str(F(1,10**400))}
    else:entry=entry.astype(complex);entry[0]+=1j
    with pytest.raises(ValueError):worker.instantiate_bounds(entry,species,structure,events)


def test_entire25_file_inventory_authenticates_unselected_bytes_before_loading(tmp_path):
    prefix=tmp_path/"prior";prefix.mkdir(mode=0o700);inventory={}
    for name in worker.private_names():
        p=prefix/name;p.write_bytes(b"opaque fixture, never parsed");p.chmod(0o600);st=p.stat()
        inventory[name]={"bytes":st.st_size,"allocated_bytes":st.st_blocks*512,"sha256":worker.digest(p)}
    assert worker.authenticate_private(prefix,inventory)==inventory
    p=prefix/"EGF_1nM_full_concentrations.npy";p.write_bytes(b"corrupt unrelated return")
    with pytest.raises(ValueError):worker.authenticate_private(prefix,inventory)
    p.write_bytes(b"opaque fixture, never parsed");p.chmod(0o644)
    with pytest.raises(ValueError):worker.authenticate_private(prefix,inventory)


def test_budget_reserves_other_project_and_exact_policy_private_allowances():
    policy={"open_phases":{worker.PHASE:{"maximum_complete_project_bytes":393216},"other":{"remaining_bytes":100}},
        "reserved_future_output_bytes":20,"new_private_caches":{"running_remaining":500},
        "maximum_project_path_visible_bytes":1_000_000,"minimum_filesystem_free_bytes":1000}
    result=worker.budget_forecast(policy,code=200,project=1000,free=1_000_000,memory=7*1024**3)
    assert result["reserved_private_bytes"]==500 and result["remaining_project_bytes"]==393136
    with pytest.raises(ValueError):worker.budget_forecast(policy,code=200,project=1000,free=394635,memory=7*1024**3)


def test_final_guard_failure_writes_one_bounded_failed_receipt_without_repeating_guard(tmp_path,monkeypatch):
    monkeypatch.setattr(worker,"ROOT",tmp_path);(tmp_path/"results").mkdir()
    p=plan_fixture();p["status"]="FROZEN";p["approval_sha256"]=dict.fromkeys(worker.APPROVALS,"c"*64)
    monkeypatch.setattr(worker,"read",lambda path:p);monkeypatch.setattr(worker,"require_plan",lambda *a,**k:None)
    monkeypatch.setattr(worker,"authenticate",lambda *a:None);monkeypatch.setattr(worker,"verify_approvals",lambda *a:None)
    monkeypatch.setattr(worker,"digest",lambda path:"a"*64)
    monkeypatch.setattr(worker.os,"sched_setaffinity",lambda *a:None,raising=False);monkeypatch.setattr(worker.resource,"setrlimit",lambda *a:None)
    monkeypatch.setattr(worker,"intake",lambda plan:{"manufactured":True})
    calls=[]
    def resources(plan,extra=0,prelaunch=False):
        calls.append((extra,prelaunch))
        if len(calls)>1:raise ValueError("late manufactured resource floor")
        return {}
    monkeypatch.setattr(worker,"resources",resources)
    assert worker.run("fixture","a"*64)==1 and len(calls)==2
    result=json.loads((tmp_path/worker.RESULT).read_text());assert result["passed"]is False
    assert "late manufactured resource floor"in result["failure"]["message"]
    with pytest.raises(FileExistsError):worker.run("fixture","a"*64)


def test_intake_reauthenticates_all_private_files_even_after_metadata_failure(monkeypatch):
    monkeypatch.setattr(worker,"contracts",lambda:{"anchor_inventory":{}})
    calls=[]
    monkeypatch.setattr(worker,"authenticate_private",lambda *args:calls.append(args)or{})
    monkeypatch.setattr(worker,"read",lambda path:(_ for _ in ()).throw(ValueError("manufactured metadata failure")))
    p={"metadata_contract_sha256":worker.contract_digest({"anchor_inventory":{}})}
    with pytest.raises(ValueError,match="manufactured metadata failure"):worker.intake(p)
    assert len(calls)==2


@pytest.mark.parametrize("mutation",[None,"bytes","missing","attempts","profile"])
def test_v1_failed_history_and_all_eight_original_files_remain_bound(tmp_path,monkeypatch,mutation):
    monkeypatch.setattr(worker,"ROOT",tmp_path);entries={}
    for name in worker.HISTORY_FILES:
        p=tmp_path/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(name.encode())
        entries[name]={"bytes":p.stat().st_size,"sha256":worker.digest(p)}
    history={"schema":"source_birth_bounds_static_failure_v1","static_metadata_intake_attempts":1,
        "draft_or_frozen_profile_created":False,"private_anchor_arrays_read":0,"ceilings_instantiated":False,
        "native_RHS_rate_ODE_LP_HTTP_constructor_calls":0,"original_held_files_unchanged":True,"entries":entries}
    if mutation=="missing":history["entries"].pop(worker.HISTORY_FILES[0])
    elif mutation=="attempts":history["static_metadata_intake_attempts"]=2
    elif mutation=="profile":history["draft_or_frozen_profile_created"]=True
    path=tmp_path/worker.HISTORY;path.parent.mkdir(exist_ok=True);path.write_bytes(worker.encoded(history))
    monkeypatch.setattr(worker,"FIXED_PINS",{**worker.FIXED_PINS,worker.HISTORY:worker.digest(path)})
    if mutation=="bytes":(tmp_path/worker.HISTORY_FILES[0]).write_bytes(b"changed after failed intake")
    if mutation is None:assert worker.authenticate_history()["preserved_files"]==8
    else:
        with pytest.raises(ValueError):worker.authenticate_history()
