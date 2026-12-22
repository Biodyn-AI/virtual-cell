"""Reproduce the F115 original Kumo predictor on a private, CPU-only Linux allocation."""
import argparse
import ast
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import tarfile

import numpy as np


def compare_kumo(reference, actual):
    for key in ('ids', 'train_ids', 'names'):
        np.testing.assert_array_equal(reference[key], actual[key])
    expected_shape = (len(reference['ids']), 999)
    if reference['quantiles'].shape != expected_shape or actual['quantiles'].shape != expected_shape:
        raise ValueError('The original Kumo model must issue 999 native quantiles per protein')
    for matrix in (reference, actual):
        np.testing.assert_array_equal(matrix['values'][:, 0], matrix['quantiles'][:, 499])
        # Pandas supplies column-major arrays to the native summary. Saving
        # the concatenated quantiles changes their layout and reduction order.
        quantiles = matrix['quantiles']
        stored_mean = matrix['values'][:, 1]
        if not np.array_equal(stored_mean, np.asfortranarray(quantiles).mean(axis=1)):
            np.testing.assert_array_equal(stored_mean, np.ascontiguousarray(quantiles).mean(axis=1))
    # Absolute native fraction units. Both bounds preceded comparison with the
    # Linux outputs. Every protein and every original quantile must agree.
    np.testing.assert_allclose(reference['values'], actual['values'], rtol=0, atol=1e-5)
    np.testing.assert_allclose(reference['quantiles'], actual['quantiles'], rtol=0, atol=1e-4)
    return dict(rows=len(reference['ids']), quantiles=actual['quantiles'].size,
                maximum_quantile=float(np.max(abs(actual['quantiles']-reference['quantiles']))),
                maximum_summary=float(np.max(abs(actual['values']-reference['values']))))


def bundle(studies, repo, output):
    family = '2026-12-08-repeat-protein-16h-transfer'
    rel = '2026-12-07-repeat-tabdpt-gpu/post_reboot'
    root = studies/family
    registry = json.loads((studies/rel/'f76_fast_original/hydrated_originals.json').read_text())
    cache = Path(registry['directory'])
    native_scripts = repo/'scripts'
    pending = ['repeat_turnover_change_originals', 'repeat_turnover_sparse_predict', 'repeat_kumo_regression']
    files = {}
    while pending:
        name = pending.pop()
        local = native_scripts/(name+'.py')
        dest = 'scripts/'+local.name
        if dest in files or not local.is_file():
            continue
        files[dest] = local
        for node in ast.walk(ast.parse(local.read_text())):
            if isinstance(node, ast.ImportFrom) and node.module:
                pending.append(node.module.split('.')[0])
            elif isinstance(node, ast.Import):
                pending.extend(alias.name.split('.')[0] for alias in node.names)
    files['scripts/'+Path(__file__).name] = Path(__file__)
    for name in ('source_packets.json','direct_packet.npz','direct_packet.json','residual_packet.npz','residual_packet.json'):
        files[f'analyses/{family}/originals/{name}'] = root/'originals'/name
    for name in ('repeat_turnover_sparse_predict.py','repeat_kumo_regression.py'):
        files[f'analyses/{family}/repro/{name}'] = root/'repro'/name
    files['old/direct_kumo_medium.npz'] = root/'originals/public/direct_kumo_medium.npz'
    selected = {}
    for k,item in registry['items'].items():
        if k.startswith('runtime/sdm/') or (k.startswith('hub/') and not k.endswith('regressor.pt')):
            local = cache/k
            if sha256(local.read_bytes()).hexdigest() != item['sha256']:
                raise ValueError(k)
            files['cache/'+k] = local
            selected[k] = item['sha256']
        elif k.endswith('/medium/regressor.pt'):
            selected[k] = item['sha256']
    local_registry = dict(directory='/workspace/f115/cache', items={k:registry['items'][k] for k in selected})
    def add(archive, name, content):
        entry = tarfile.TarInfo(name)
        entry.size = len(content)
        archive.addfile(entry, io.BytesIO(content))
    with tarfile.open(output, 'w:gz') as archive:
        checks = {}
        for name, local in sorted(files.items()):
            content = local.read_bytes()
            add(archive, name, content)
            checks[name] = sha256(content).hexdigest()
        content = (json.dumps(local_registry, indent=2)+'\n').encode()
        for name in ('cache/cache_verification.json',f'analyses/{rel}/f76_fast_original/hydrated_originals.json'):
            add(archive, name, content)
            checks[name] = sha256(content).hexdigest()
        checks.update({'cache/'+k:v for k,v in selected.items()})
        add(archive,'inputs.sha256',''.join(f'{v}  {k}\n' for k,v in sorted(checks.items())).encode())


def admit(root):
    area = root/'runpod_cpu'
    public = root/'originals/public'
    def read(path):
        return json.loads(path.read_text())
    def digest(path):
        return sha256(path.read_bytes()).hexdigest()
    direct = 'direct_kumo_medium'
    local, remote = [read(folder/(direct+'.json')) for folder in (public,area)]
    if {k:v for k,v in local.items() if k!='output'} != {k:v for k,v in remote.items() if k!='output'}:
        raise ValueError('Different direct-case registration, model or checkpoint')
    with np.load(public/(direct+'.npz')) as ref, np.load(area/(direct+'.npz')) as issued:
        equivalence = compare_kumo(ref,issued)
    if digest(public/(direct+'.npz')) != local['output'] or digest(area/(direct+'.npz')) != remote['output']:
        raise ValueError('Different signed direct reference')
    stem = 'residual_kumo_medium'
    table, side = area/(stem+'.npz'), area/(stem+'.json')
    row = read(side)
    packet = root/'originals/residual_packet.npz'
    if (row['output']!=digest(table) or row['packet']!=digest(packet) or row['held_outcomes_read']!=0 or
            row['sources']!=local['sources'] or row['source']!=local['source'] or row['wrapper']!=local['wrapper'] or
            row['rows']!=1024 or row['queries']!=local['queries']):
        raise ValueError('Invalid native residual')
    if digest(area/'independent_first.npz') != row['output'] or digest(area/'independent_first.json') != digest(side):
        raise ValueError('Original residual did not repeat exactly')
    measures = [read(area/(key+'_resources.json')) for key in ('direct1','residual1','residual2')]
    if any(v['status']!=0 or v['maximum_rss_bytes']>=4*2**30 or '--as=4294967296' not in v['command'] for v in measures):
        raise ValueError('Native CPU job violated its resource allocation')
    with np.load(packet) as source, np.load(table) as predictions:
        np.testing.assert_array_equal(source['ids'],predictions['ids'])
        np.testing.assert_array_equal(source['train_ids'],predictions['train_ids'])
        if not np.isfinite(predictions['quantiles']).all():
            raise ValueError('Nonfinite predictive distribution')
        compare_kumo(predictions,predictions)
    proof = dict(direct=equivalence, reference=local['output'], linux=remote['output'], residual=row['output'],
                 exact_repeat=digest(area/'independent_first.npz'), cpu_runs=measures, held_outcomes_read=0)
    (area/'verified.json').write_text(json.dumps(proof,indent=2)+'\n')
    # Hard links expose only complete, verified USB files. Install the sidecar
    # last because the independent biological reader is watching for it.
    for path in (table,side):
        dest=public/path.name
        if dest.exists():
            if digest(dest)!=digest(path):raise ValueError('Another native writer already published a different bank')
        else:
            os.link(path,dest)


def compare_tabdpt(root, reference_dir, linux_dir, role, count):
    from repeat_turnover_change_gpu import discrepancy
    stage = root/'originals'
    packet = sha256((stage/(role+'_packet.npz')).read_bytes()).hexdigest()
    checks = []
    for i in range(count):
        basename = f'{i:03d}'
        members = [r/'raw_tabdpt'/role/basename for r in (reference_dir,linux_dir)]
        metadata = [json.loads(p.with_suffix('.json').read_text()) for p in members]
        for p,m in zip(members,metadata):
            if m['index']!=i or m['packet']!=packet or m['output']!=sha256(p.with_suffix('.npz').read_bytes()).hexdigest():
                raise ValueError('Different native TabDPT call')
        with np.load(members[0].with_suffix('.npz')) as ref, np.load(members[1].with_suffix('.npz')) as actual:
            for kind in ('x_src','y_src'):
                np.testing.assert_array_equal(ref[kind],actual[kind])
            if ref['raw'].shape!=(metadata[0]['rows'],1,2064):
                raise ValueError('Different head dimensions')
            checks.append(discrepancy(ref['raw'].ravel(),actual['raw'].ravel(),.001,.00005))
    summary = None
    if count==32:
        targets = [p/'public'/(role+'_tabdpt.npz') for p in (reference_dir,linux_dir)]
        with np.load(targets[0]) as ref, np.load(targets[1]) as actual:
            for field in ('ids','train_ids','names'):
                np.testing.assert_array_equal(ref[field],actual[field])
            summary=discrepancy(ref['values'],actual['values'],1e-5,2e-6)
    return dict(packet=packet,raw=checks,native_summary=summary,raw_calls=count,held_outcomes_read=0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='operation',required=True)
    build = sub.add_parser('bundle')
    for arg in ('studies','repo','output'):
        build.add_argument(arg,type=Path)
    test = sub.add_parser('compare')
    for arg in ('reference','actual','receipt'):
        test.add_argument(arg,type=Path)
    sub.add_parser('admit').add_argument('root',type=Path)
    td=sub.add_parser('tabdpt')
    for arg in ('root','reference_dir','linux_dir','receipt'):
        td.add_argument(arg,type=Path)
    td.add_argument('role',choices=('direct','residual'))
    td.add_argument('count',type=int,choices=range(1,33))
    args = parser.parse_args()
    if args.operation == 'bundle':
        bundle(args.studies,args.repo,args.output)
    elif args.operation == 'admit':
        admit(args.root)
    elif args.operation == 'tabdpt':
        check=compare_tabdpt(args.root,args.reference_dir,args.linux_dir,args.role,args.count)
        args.receipt.write_text(json.dumps(check,indent=2)+'\n')
    else:
        with np.load(args.reference) as ref, np.load(args.actual) as new:
            proof = compare_kumo(ref,new)
        for name in ('reference','actual'):
            proof[name] = sha256(getattr(args,name).read_bytes()).hexdigest()
        args.receipt.write_text(json.dumps(proof,indent=2)+'\n')
