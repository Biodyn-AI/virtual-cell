"""Issue Kumo Large CDFs while retaining only the initialized weights across regressions."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np


QUANTILES = tuple(f'q{i:03d}' for i in range(1,1000))


def run_model(model, train, response, queries):
    """Fit one marker, preserving the original estimator count and batch boundaries."""
    if len(queries) != 768:
        raise ValueError('Expected exactly three 256-cell query batches')
    pieces = []
    try:
        model.fit(x=train, y=response, num_estimators=8)
        for start in range(0,768,256):
            output = model.predict(queries[start:start+256])
            if output.numerical_columns != QUANTILES:
                raise ValueError('Wrong Kumo quantile columns')
            pieces.append(output)
    finally:
        model.clear()
    return pieces


def compare(path, ids, cdf, source):
    with np.load(path) as old:
        np.testing.assert_array_equal(old['ids'],ids)
        np.testing.assert_array_equal(old['source'],source)
        np.testing.assert_array_equal(old['cdf'],cdf,strict=True)


class Regressor:
    def __init__(self):
        import sdm
        import torch
        torch.manual_seed(42)
        self.model = sdm.models.KumoTabular(task='regression',size='large',device='cuda')
        # Match the state immediately after fresh construction, even if a future
        # model constructor consumes random numbers while loading its weights.
        self.cpu = torch.get_rng_state()
        self.gpu = torch.cuda.get_rng_state()

    def predict(self, x, y, query):
        import pandas as pd
        import sdm
        import torch
        from scripts.repeat_surface_public import GRID, quantile_cdf

        def table(frame):
            return sdm.TableTensor.from_pandas(df=frame,stypes={k:'numerical' for k in frame},
                                               device='cuda')

        columns = [f'x{i}' for i in range(x.shape[1])]
        train = table(pd.DataFrame(np.log1p(x.astype(float)), columns=columns))
        future = table(pd.DataFrame(np.log1p(query.astype(float)),columns=columns))
        forecasts = []
        for target in y.T:
            if np.ptp(target) == 0:
                forecasts.append(np.tile(target[0] <= GRID[:-1], (len(query),1)))
                continue
            response = table(pd.DataFrame({'target':np.log1p(target.astype(float))}))
            torch.set_rng_state(self.cpu)
            torch.cuda.set_rng_state(self.gpu)
            with torch.inference_mode():
                outputs = run_model(self.model,train,response,future)
                # The numerical table is already in quantile order. Avoid rebuilding
                # 999 Arrow and pandas columns for each prediction chunk.
                values = torch.cat([part.numerical for part in outputs],dim=0).cpu().numpy()
                forecasts.append(quantile_cdf(values))
        cdf = np.stack(forecasts,axis=1).clip(0,1).astype('float32')
        if not np.isfinite(cdf).all() or np.any(np.diff(cdf)<-1e-5):
            raise ValueError('Invalid predicted distribution')
        return cdf


def distribute(sources, workers):
    if not 1 <= workers <= len(sources):
        raise ValueError('Each worker needs at least one donor')
    return [sources[i::workers] for i in range(workers)]


def run_group(sources, out, reference):
    begin = perf_counter()
    model = Regressor()
    initialized = perf_counter()
    records = {}
    print('Initialized',initialized-begin,flush=True)
    for path in sources:
        start = perf_counter()
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(path) as sample:
            ids = sample['ids']
            cdf = model.predict(sample['x'],sample['y'],sample['query'])
        predicted = perf_counter()
        if reference:
            compare(reference/path.name,ids,cdf,digest)
        np.savez_compressed(out/path.name,ids=ids,cdf=cdf,source=digest)
        records[path.stem] = dict(seconds=predicted-start,sha256=hashlib.sha256(cdf.tobytes()).hexdigest())
        print(path.stem,round(predicted-start,3),flush=True)
    return dict(init_seconds=initialized-begin, run_seconds=perf_counter()-initialized,donors=records)


def issue(inputs, out, reference, workers=1):
    out.mkdir(exist_ok=True,parents=True)
    if reference:
        # The archive selects the authorized inputs. Never scan other donors in inputs.
        sources = [inputs/p.name for p in sorted(reference.glob('*.npz'))]
        if len(sources) != 27 or reference.resolve()==out.resolve():
            raise ValueError('Expected a separate 27-donor comparison bank')
    else:
        sources = sorted(inputs.glob('*.npz'))
    if not sources or any((out/p.name).exists() for p in sources):
        raise ValueError('Require input files and a fresh destination')
    jobs = distribute(sources,workers)
    start = perf_counter()
    if workers == 1:
        results = [run_group(jobs[0],out,reference)]
    else:
        # Distinct CUDA contexts isolate RNG and fit caches. Only entire donors
        # are partitioned. Each keeps all eight estimators and the three batches.
        import multiprocessing
        with multiprocessing.get_context('spawn').Pool(workers) as pool:
            results = pool.starmap(run_group, [(job,out,reference) for job in jobs])
    records = {key:v for result in results for key,v in result.pop('donors').items()}
    info = dict(archived_equality=bool(reference),workers=results,
                total_seconds=perf_counter()-start,donors=records)
    (out/'benchmark.json').write_text(json.dumps(info,indent=2)+'\n')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('inputs',type=Path)
    cli.add_argument('out',type=Path)
    cli.add_argument('--reference',type=Path)
    cli.add_argument('--workers',type=int,default=1)
    args = cli.parse_args()
    issue(args.inputs,args.out,args.reference,args.workers)
