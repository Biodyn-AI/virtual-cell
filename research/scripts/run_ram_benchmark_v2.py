"""Three sealed stages of a retrospective processed-export ERK benchmark."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import stat
import sys
import time
import shutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
POLICY = 'results/resource_budget_phase_v33.json'
POLICY_SHA = 'db406dd308f3e4a2c8f47ffd10ccc9f086e8dccc5c4da9793adb9d408fd752dd'
STAGES = ('model', 'development', 'score')


def sha(path):
    checksum = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(262144), b''):
            checksum.update(chunk)
    return checksum.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_new(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, separators=(',', ':'), allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def require_previous(plan, stage, protocol_sha, expected_seals=None):
    """No response phase can precede its successful byte-authenticated seals."""
    if stage not in STAGES:
        raise ValueError('Unknown benchmark phase')
    previous = {}
    cache = Path(plan['private_directory'])
    needed_stages = STAGES[:STAGES.index(stage)]
    if set(expected_seals or {}) != set(needed_stages):
        raise ValueError('Externally recorded prior seal hashes required')
    for needed in needed_stages:
        seal_path = ROOT / 'runs' / f'ram_benchmark_v2_{needed}.json'
        if sha(seal_path) != expected_seals[needed]:
            raise ValueError('Prior seal changed from its external hash')
        seal = read_json(seal_path)
        if (seal.get('passed') is not True or seal.get('stage') != needed
                or seal.get('protocol_sha256') != protocol_sha):
            raise ValueError('Successful matching prior seal required')
        for name, entry in seal['inventory'].items():
            path = cache / name
            if (path.resolve().parent != cache.resolve() and cache.resolve() not in path.resolve().parents):
                raise ValueError('Prior inventory escaped the private journal')
            if path.stat().st_size != entry['bytes'] or sha(path) != entry['SHA256']:
                raise ValueError('Sealed prior bytes changed')
        payload = Path(seal['payload']['path'])
        if payload.resolve() not in [(cache / name).resolve() for name in seal['inventory']]:
            raise ValueError('Prior payload is not in its sealed inventory')
        if sha(payload) != seal['payload']['SHA256']:
            raise ValueError('Prior payload changed')
        previous[needed] = read_json(payload)
        if previous[needed].get('passed') is not True:
            raise ValueError('Prior payload failed')
    return previous


def authenticate(plan, path, expected):
    if (sha(path) != expected or plan.get('schema') != 'ram_erk_prediction_plan_v2'
            or plan.get('status') != 'FROZEN' or plan.get('numeric_access_order') != list(STAGES)):
        raise ValueError('Exact frozen benchmark protocol required')
    if plan['input_sha256'].get(POLICY) != POLICY_SHA:
        raise ValueError('Registered resource policy required')
    for name, digest in {**plan['input_sha256'], **plan['approval_sha256']}.items():
        if sha(ROOT / name) != digest:
            raise ValueError('Protocol input or review changed: ' + name)
    if set(plan['approval_sha256']) != {'results/ram_benchmark_v2_root_review.json',
                                      'results/ram_benchmark_v2_peer_review.json'}:
        raise ValueError('Both protocol reviews required')
    if not all(read_json(ROOT / name)['passed'] is True for name in plan['approval_sha256']):
        raise ValueError('Protocol review failed')
    if plan['private_directory'] != '/home/ubuntu/.cache/vhcell-ram-benchmark-v2':
        raise ValueError('Registered fresh journal required')
    if sha(ROOT / POLICY) != POLICY_SHA:
        raise ValueError('Resource policy changed')


def journal_inventory(cache):
    return {str(path.relative_to(cache)): {'bytes': path.stat().st_size, 'SHA256': sha(path)}
            for path in sorted(cache.rglob('*')) if path.is_file()}


def resources(plan, prelaunch=False):
    policy = read_json(ROOT / POLICY)
    code = sum((ROOT / name).stat().st_size for name in plan['project_files'] if (ROOT / name).is_file())
    cap = policy['open_phases']['ram_processed_benchmark_v2']['maximum_complete_project_bytes']
    cache = Path(plan['private_directory'])
    allocated = logical = 0
    if cache.exists():
        for path in [cache, *cache.rglob('*')]:
            info = path.lstat()
            if (info.st_uid != 1000 or not (stat.S_ISREG(info.st_mode) or stat.S_ISDIR(info.st_mode))
                    or stat.S_IMODE(info.st_mode) != (0o700 if path.is_dir() else 0o600)
                    or (path.is_file() and info.st_nlink != 1)):
                raise ValueError('Private journal identity or permissions')
            allocated += info.st_blocks * 512
            logical += info.st_size
    private_cap = policy['new_private_cache']['maximum_bytes']
    future = cap-code + policy['reserved_future_output_bytes'] + sum(
        phase['remaining_bytes'] for name,phase in policy['open_phases'].items()
        if name != 'ram_processed_benchmark_v2')
    project = sum(path.stat().st_size for path in ROOT.rglob('*') if path.is_file())
    free = shutil.disk_usage(ROOT).free
    memory = next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines()
                  if line.startswith('MemAvailable:'))
    if code > cap or max(logical, allocated) > private_cap:
        raise ValueError('Registered project phase or private journal cap')
    if (project+future >= 1024**3 or free-future-(private_cap-max(logical, allocated))
            -policy['closed_Ram_private_unused_bytes_still_conservatively_reserved'] < 1024**3):
        raise ValueError('Project cap or filesystem free floor')
    if memory < (7 if prelaunch else 6)*1024**3:
        raise ValueError('Available-memory floor')
    return {'project_bytes': project, 'phase_bytes': code, 'free_bytes': free,
            'MemAvailable_bytes': memory, 'private_logical_including_directories': logical,
            'private_allocated_including_directories': allocated}


def stage_payload(plan, stage, protocol_sha, expected_seals):
    previous = require_previous(plan, stage, protocol_sha, expected_seals)
    cache = Path(plan['private_directory'])
    if stage == 'model':
        if cache.exists() or cache.is_symlink():
            raise ValueError('Model stage requires a fresh journal')
        cache.mkdir(mode=0o700)
        model = load_script('predict_ram_erk_v2')
        native = model.runner(plan, protocol_sha)
        return cache / 'native/native_result.json', native
    return data_stage(plan, stage, previous, protocol_sha)


def data_stage(plan, stage, previous, protocol_sha):
    # The response reader and arithmetic are imported only after prior seals pass.
    import numpy as np
    from vhcell.ram_benchmark import contrast_wells, fit_day1_gain, score_day

    cache = Path(plan['private_directory'])
    sources = plan['data_sources']
    reader = load_script('read_ram_benchmark_v1')
    phase = 'development' if stage == 'development' else 'holdout'
    aggregates = reader.read_benchmark(sources['erk']['path'], sources['tx']['path'],
        sources['structural']['path'], phase=phase, authorized=True,
        expected={key+'_SHA256': sources[key]['SHA256'] for key in ('erk','tx','structural')})
    aggregate_path = cache / f'{stage}_aggregates.json'
    write_new(aggregate_path, aggregates)
    metadata = aggregates['well_metadata']
    sums, counts = np.asarray(aggregates['sums']), np.asarray(aggregates['counts'])
    native = previous['model']['prediction_contrasts']
    if set(native) != {'source_zero','withdrawal4h'}:
        raise ValueError('Both registered native initializers required')
    native_cases = {(initializer, clock): values for initializer, values in native.items() for clock in (30,31)}

    def observations(replicate):
        indices = [index for index,row in enumerate(metadata) if row[0] == replicate]
        selected_counts = counts[indices]
        if np.any(selected_counts <= 0):
            raise ValueError('Every frozen well-frame must be estimable')
        means = sums[indices] / selected_counts
        return {clock: contrast_wells(means, selected_counts, [metadata[index] for index in indices], clock)
                for clock in (30,31)}

    def serial(value):
        if isinstance(value, dict):
            return {str(key): serial(item) for key,item in value.items()}
        if isinstance(value, (list,tuple)):
            return [serial(item) for item in value]
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        return value

    result = {'passed': True, 'stage': stage, 'protocol_sha256': protocol_sha,
              'aggregation': {'path': str(aggregate_path), 'SHA256': sha(aggregate_path)},
              'scope': 'Retrospective processed-export contrast; original physiological benchmark remains gated.'}
    if stage == 'development':
        observed = observations(1)
        gain = fit_day1_gain(native_cases, observed[31]['effects'], 'source_zero')
        result.update(gain=gain, gain_fit_case={'initializer':'source_zero','clock':31,'day':1},
            day1_observations=serial(observed),
            day1_by_clock={str(clock): observed[clock]['effects'].tolist() for clock in (30,31)},
            calibrated_predictions={initializer: {str(clock): (gain*np.asarray(values)).tolist()
                for clock in (30,31)} for initializer,values in native.items()},
            baselines={'zero': np.zeros((8,11)).tolist(),
                       'day1_transfer': {str(clock): observed[clock]['effects'].tolist() for clock in (30,31)}})
    elif stage == 'score':
        development = previous['development']
        gain = development['gain']
        # Authenticate that scoring carries exactly the sealed predictions.
        for initializer, values in native.items():
            for clock in (30,31):
                if not np.array_equal(gain*np.asarray(values),
                        development['calibrated_predictions'][initializer][str(clock)]):
                    raise ValueError('Calibrated prediction changed')
        day1 = {int(clock): values for clock,values in development['day1_by_clock'].items()}
        scores = {}
        all_observed = {}
        for replicate in (2,3):
            observed = observations(replicate)
            effects = {clock: observed[clock]['effects'] for clock in (30,31)}
            scores[replicate] = score_day(gain, native_cases, effects, day1)
            all_observed[replicate] = observed
            for initializer in native:
                for clock in (30,31):
                    metric = scores[replicate]['model'][initializer][clock]
                    for baseline in ('zero','day1_transfer'):
                        denominator = scores[replicate][baseline][clock]['mae']
                        metric['skill_vs_'+baseline] = None if denominator == 0 else 1-metric['mae']/denominator
            primary = scores[replicate]['model']['source_zero'][31]['mae']
            scores[replicate]['primary_lower_MAE_than_both_baselines'] = bool(
                primary < scores[replicate]['zero'][31]['mae'] and
                primary < scores[replicate]['day1_transfer'][31]['mae'])
        result.update(gain=gain, scores=serial(scores), observed=serial(all_observed),
                      primary_improves_both_days=all(scores[rep]['primary_lower_MAE_than_both_baselines']
                                                     for rep in (2,3)))
    else:
        raise ValueError('Unknown response phase')
    payload = cache / f'{stage}_payload.json'
    write_new(payload, result)
    return payload, result


def child(plan, stage, protocol_sha, expected_seals):
    os.umask(0o077)
    os.sched_setaffinity(0, {0})
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CPU, (1500, 1500))
    output = ROOT / 'runs' / f'ram_benchmark_v2_{stage}.json'
    if output.exists():
        raise ValueError('Fresh stage result required')
    seal = {'passed': False, 'stage': stage, 'protocol_sha256': protocol_sha,
            'failure': None, 'expected_prior_seals': expected_seals,
            'resources_before': resources(plan, True)}
    try:
        payload, result = stage_payload(plan, stage, protocol_sha, expected_seals)
        seal.update(passed=result['passed'], payload={'path': str(payload), 'SHA256': sha(payload)},
                    inventory=journal_inventory(Path(plan['private_directory'])))
    except Exception as error:
        seal['failure'] = type(error).__name__ + ': ' + str(error)
        seal['inventory'] = journal_inventory(Path(plan['private_directory']))
    seal['resources_after'] = resources(plan)
    write_new(output, seal)
    print(json.dumps({'stage': stage, 'passed': seal['passed'], 'seal_SHA256': sha(output)}), flush=True)
    return 0 if seal['passed'] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--sha256', required=True)
    parser.add_argument('--stage', choices=STAGES, required=True)
    parser.add_argument('--child', action='store_true')
    parser.add_argument('--model-seal-sha256')
    parser.add_argument('--development-seal-sha256')
    args = parser.parse_args()
    plan = read_json(args.protocol)
    authenticate(plan, args.protocol, args.sha256)
    resources(plan, True)
    expected_seals = {stage:digest for stage,digest in (
        ('model',args.model_seal_sha256),('development',args.development_seal_sha256)) if digest is not None}
    require_previous(plan, args.stage, args.sha256, expected_seals)
    if args.child:
        return child(plan, args.stage, args.sha256, expected_seals)
    supervisor = load_script('supervise_lm_payloads')
    peak = [0]
    last = [0.0]

    def probe():
        memory = 0
        for info in [{'pid':os.getpid()}, *supervisor.owned_descendants()]:
            try:
                lines = (Path('/proc') / str(info['pid']) / 'status').read_text().splitlines()
                memory += next(int(line.split()[1])*1024 for line in lines if line.startswith('VmRSS:'))
            except (FileNotFoundError, StopIteration):
                pass
        peak[0] = max(peak[0], memory)
        if memory > 2684354560:
            raise ValueError('Aggregate owned-child RSS cap')
        if time.monotonic()-last[0] >= 1:
            authenticate(plan, args.protocol, args.sha256)
            require_previous(plan, args.stage, args.sha256, expected_seals)
            resources(plan)
            last[0] = time.monotonic()

    prior_arguments = [argument for stage,digest in expected_seals.items()
                       for argument in (f'--{stage}-seal-sha256',digest)]
    result = supervisor.supervised([str(ROOT / '.venv/bin/python'), '-B', str(ROOT / 'scripts/run_python.py'),
        '-B', str(Path(__file__)), '--protocol', str(args.protocol), '--sha256', args.sha256,
        '--stage', args.stage, '--child', *prior_arguments], ROOT / 'runs' / f'ram_benchmark_v2_{args.stage}.log',
        wall_seconds=1620, log_cap=8192, probe=probe)
    result.update(stage=args.stage, protocol_sha256=args.sha256, expected_prior_seals=expected_seals,
                  peak_owned_RSS_bytes=peak[0])
    write_new(ROOT / 'runs' / f'ram_benchmark_v2_{args.stage}_exit.json', result)
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
