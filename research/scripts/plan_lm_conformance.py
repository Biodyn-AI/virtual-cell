"""Prepare a nonexecutable tiny LM contract matrix; never import native LM."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
CANDIDATE_COMMIT='bc58524c2d76c1b84313672b72b140f7f40b7819'
SOURCE_RECEIPT='results/isosplicer_lm_conformance_source_v1.json'


def validate_fixture(fixture):
    for key, maximum in [('seed',2**31-1),('replicate',2**31-1),('max_steps',10000)]:
        value=fixture.get(key)
        if isinstance(value,bool) or not isinstance(value,int) or not 1<=value<=maximum:
            raise ValueError('Explicit positive bounded '+key+' required')
    # seed=0 asks the source RNG to add a clock-derived seed. writeInterval=0
    # reaches a source final-fill loop whose increment is zero; do not call it.
    for key in ['max_time_s','write_interval_s','hook_interval_s']:
        value=fixture.get(key)
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<=0:
            raise ValueError('Finite positive '+key+' required')
    counts=fixture.get('initial_counts')
    if not isinstance(counts,list) or not counts or any(isinstance(v,bool) or not isinstance(v,int) or not 0<=v<2**31 for v in counts):
        raise ValueError('Counts must fit both native unsigned view and signed HDF5 records')


def prepare(output):
    receipt=json.loads((ROOT/SOURCE_RECEIPT).read_text())
    if receipt['candidate_commit']!=CANDIDATE_COMMIT or receipt['source_identity_verified'] is not True:
        raise ValueError('Authenticated candidate source receipt required')
    fixture={'seed':20261117,'replicate':1,'max_steps':1000,'max_time_s':5.0,
             'write_interval_s':0.05,'hook_interval_s':0.01,'initial_counts':[0,1,17]}
    validate_fixture(fixture)
    names=[SOURCE_RECEIPT,'scripts/plan_lm_conformance.py','tests/test_lm_conformance_plan.py',
           'results/isosplicer_lm_source_stage_v1.json','results/isosplicer_lm_selected_source_manifest_v1.json',
           'results/isosplicer_lm_cpu_route_source_v1.json']
    pins={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in names}
    plan={'schema_version':1,'status':'DRAFT_NOT_EXECUTABLE','prepared_utc':datetime.now(timezone.utc).isoformat(),
          'candidate_commit':CANDIDATE_COMMIT,'historical_publication_engine_resolved':False,
          'input_sha256':pins,'native_import_or_run_authorized':False,'native_import_or_run_calls':0,
          'base_synthetic_fixture':fixture,'no_gene_or_cell_parameter_branch':True,
          'cases':[
              {'name':'seed_repeatability','contract':'Two fresh pure-birth files/solvers with the same positive seed and replicate; numeric HDF5 counts/times bitwise equal. Do not compare complete HDF5 bytes or demand different-seed outcomes differ.'},
              {'name':'borrowed_unsigned_view','contract':'Inside a live hook only: two fresh views share memory, dtype equals uintc and sizeof(unsigned int); writable and not OWNDATA. Set an inert Scratch count17; fresh view and copied final state/HDF5 see17. Keep copied values only after callbacks; no live view after model destruction.'},
              {'name':'hook_return_refresh','contract':'A constant-rate Clock source plus initially zero Gate→Product. First hook sets Gate=1. Return0 and return1 branches retain identical pre-hook prefix; return0 must leave cached inactive Gate propensity untouched, while return1 activates it. Positive rates/counts bounded and fixed before outcomes; no unsafe Gate-depletion underflow control.'},
              {'name':'event_crossing_hook','contract':'A one-step Clock baseline yields synthetic first-event time tau from final step-limited output. Replay same seed with hook_interval=tau/4: exactly one callback, after the event at tau, not four deadline callbacks or a callback at tau/4. This is a declared synthetic baseline-derived test, not biological parameter fitting.'},
              {'name':'horizon_before_equal_after','contract':'Using that identical first-event tau, fresh runs at nextafter(tau,-infinity), tau, nextafter(tau,+infinity), maxSteps1 and positive write interval. Copy onEnd state: event/hook counts0/0/1 because source breaks at time>=maxTime BEFORE event/hook. HDF5 may omit a non-grid final endpoint; do not invent one.'},
              {'name':'HDF5_metadata','contract':'Authenticate seed/maxTime/writeInterval parameters, Model/Reaction/InitialSpeciesCounts and Parameters/SpeciesNames; Simulations/0000001/SpeciesCounts int32, SpeciesCountTimes float64. Check names/order/shapes/finiteness/nonnegative small counts and declared grid/source tolerance. Do not confuse signed stored counts with unsigned borrowed view.'}],
          'source_caveats':['No hook at t=0 from hookSimulation; onBegin return value is ignored after initial propensity calculation.',
              'Hook occurs after an event, at most once per event, advances one deadline and refreshes all propensities only on nonzero return.',
              'Positive writeInterval mandatory; zero source mode is not exercised because final-fill can fail to progress.',
              'No uint/int32 overflow, view lifetime extension, CUDA fallback, genome/workbook, splicing biology, resource-pool or predictive-accuracy claim.'],
          'unresolved_execution_gates':['Pinned CPU binary/build/environment completion and full runtime notice/provenance receipt',
              'Exact runner/native-case tests independently reviewed before import; source-only fixture validation is not runtime conformance',
              'New frozen executable protocol binding runner/tests/binary/libraries/private import path and source hashes',
              'Root-approved native scratch/RAM/CPU/output reservation and once-only technical authorization'],
          'proposed_budget_not_authorization':{'CPU_affinity_count':1,'CPU_seconds':30,'wall_seconds':60,
              'RAM_bytes':512*1024**2,'private_scratch_bytes':8*1024**2,'durable_receipt_bytes':128*1024},
          'test_scope':'Only fixture input guards run now; no lm/pyLM import, HDF5 file creation, SSA or native call.'}
    encoded=(json.dumps(plan,indent=2,allow_nan=False)+'\n').encode()
    with (ROOT/output).open('xb') as stream:stream.write(encoded)
    return {'draft':output,'sha256':hashlib.sha256(encoded).hexdigest(),'native_calls':0}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',required=True)
    print(json.dumps(prepare(parser.parse_args().output)))
