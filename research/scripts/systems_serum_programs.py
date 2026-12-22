"""Study 758. An annotation-only representation of human gene programs."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, eigsh


REPO = Path(__file__).resolve().parents[1]
FOLDER = '2026-12-18-systems-serum-programs'
REFERENCE = REPO/'results/systems_serum_programs.json'
PLAN = '06d93bb71f0a9143c4cc59c61e7a8c2b8f6c4b411b749a281d9ff8a77dcdce3b'
SOURCE = {
    'atlas':'76e14ddd6fca9a825ed1c05b23a8cd18686de99632b64228cc871156573efd62',
    'tf-occupancy':'d4b45863b72ceb1640405fb9d3637d157e591427ff4b5dcd17d0f3653d54638c',
}
FAMILIES = ('tf', 'pathway', 'metabolic', 'promoter')
WIDTH = 10


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def checked(path, expected):
    if digest(path) != expected:
        raise ValueError(f'Unexpected digest of {path.name}')
    return path


def program(matrix, *, counts=False):
    """Project active membership rows. Empty rows never affect centering."""
    x = sparse.csr_matrix(matrix, dtype=np.float64, copy=True)
    x.sum_duplicates()
    x.eliminate_zeros()
    if not np.isfinite(x.data).all() or (counts and (x.data < 0).any()):
        raise ValueError('Invalid annotation')
    if counts:
        x.data = np.log1p(x.data)
    links = x.getnnz(axis=1)
    present = links > 0
    x = x[present][:, x.getnnz(axis=0) > 0]
    n, m = x.shape
    if min(n, m) <= WIDTH + 1:
        raise ValueError('Too few active rows or columns')
    length = np.sqrt(x.multiply(x).sum(axis=1).A1)
    x.data /= np.repeat(length, np.diff(x.indptr))
    mean = x.sum(axis=0).A1 / n
    total = n * (1. - mean @ mean)
    if total < 1.e-8:
        raise ValueError('No centered variance')

    # X' (I - 11'/n) X. Never form the much larger gene-by-gene kernel.
    def multiply(vector):
        scores = x @ vector
        return x.T @ (scores - scores.mean())

    covariance = LinearOperator((m, m), matvec=multiply, dtype=np.float64)
    eigen, axes = eigsh(covariance, k=WIDTH+1, which='LA', tol=1.e-12,
                        v0=np.random.default_rng(758).standard_normal(m))
    eigen, axes = eigen[::-1], axes[:, :0:-1]
    tol = eigen[0] * 1.e-10
    if eigen[WIDTH-1] <= tol or np.any(-np.diff(eigen) <= tol):
        raise ValueError('Rank deficiency or ambiguous principal axis')
    magnitude = abs(axes)
    anchor = np.argmax(magnitude >= magnitude.max(0) - 1.e-12, axis=0)
    axes *= np.sign(axes[anchor, np.arange(WIDTH)])
    features = np.zeros((len(links), WIDTH))
    features[present] = x @ axes - mean @ axes
    info = dict(supported=n, active_columns=m, links=x.nnz, eigenvalues=eigen.tolist(),
                fraction=float(eigen[:WIDTH].sum() / total))
    return np.log1p(links.astype(np.int64)), features, info


def validate(packet, size):
    if set(packet) != {'genes', 'degree', 'embedding'}:
        raise ValueError('Unexpected fields')
    genes, degree, embedding = (packet[key] for key in ('genes', 'degree', 'embedding'))
    if (genes.shape != (size,) or genes.dtype.kind != 'U' or len(set(genes)) != size
            or np.any(genes == '') or degree.shape != (size, len(FAMILIES))
            or embedding.shape != (size, WIDTH * len(FAMILIES))):
        raise ValueError('Invalid gene roster or block sizes')
    if (not all(x.dtype == np.float64 and np.isfinite(x).all() for x in (degree, embedding))
            or np.any(degree < 0) or (embedding.reshape(size, len(FAMILIES), WIDTH)[degree == 0] != 0).any()):
        raise ValueError('Invalid or unsupported features')


def load_programs(root):
    """Load only the three fields authenticated by the repository receipt."""
    base = Path(root) / FOLDER / 'issued'
    note = json.loads(checked(base/'issued.json', digest(REFERENCE)).read_bytes())
    if note['study'] != 758 or note['plan'] != PLAN or note['source'] != SOURCE:
        raise ValueError('Different study or source')
    with np.load(checked(base/'programs.npz', note['files']['programs.npz'])) as f:
        packet = dict(f)
    validate(packet, 19301)
    return packet


def inputs(root):
    """Read the three 706 graph inputs directly. Do not use any assay loader."""
    def source(layer, names):
        base = root / ('2026-12-18-systems-' + layer) / 'issued'
        note = json.loads(checked(base/'issued.json', SOURCE[layer]).read_bytes())
        return [checked(base/(key+'.npz'), note['files'][key+'.npz']) for key in names]

    meta, tf, paths, gpr = source('atlas', ('metadata', 'transcription', 'pathways', 'gpr'))
    occupancy, = source('tf-occupancy', ('occupancy',))
    with np.load(meta) as table, np.load(occupancy) as annotation:
        genes = table['genes']
        np.testing.assert_array_equal(genes, annotation['genes'])
        paired = annotation['paired']
        if paired.shape != (19301, 340) or np.any(paired[~annotation['mask_paired']]):
            raise ValueError('Unexpected promoter coverage')
        matrices = (sparse.load_npz(tf), sparse.load_npz(paths)[:, table['pathway_use']],
                    sparse.load_npz(gpr)[:, table['gpr_use']], sparse.csr_matrix(paired))
    for block, expected in zip(matrices, (44764, 84325, 1871, 1530536), strict=True):
        if block.shape[0] != 19301 or block.nnz != expected:
            raise ValueError('Unexpected annotation matrix')
    return genes, matrices


def issue(dest):
    checked(dest/'plan.md', PLAN)
    checked(REPO/'docs/repeat_systems_serum_programs_plan.md', PLAN)
    code = {key: digest(REPO/key) for key in
            ('scripts/systems_serum_programs.py', 'tests/test_systems_serum_programs.py')}
    genes, matrices = inputs(dest.parent)
    controls, blocks, families = [], [], {}
    for j, (name, x) in enumerate(zip(FAMILIES, matrices, strict=True)):
        if sys.platform == 'darwin':
            while subprocess.check_output(['sysctl', '-n', 'kern.memorystatus_vm_pressure_level']).strip() != b'1':
                time.sleep(8)
        degree, embedding, report = program(x, counts=name == 'promoter')
        controls.append(degree)
        blocks.append(embedding)
        families[name] = dict(degree_column=j, start=j*WIDTH, stop=(j+1)*WIDTH, **report)
        print(name, report, flush=True)
    values = dict(genes=genes, degree=np.column_stack(controls), embedding=np.column_stack(blocks))
    validate(values, 19301)
    folder = dest/'issued'
    folder.mkdir()
    path = folder/'programs.npz'
    with path.open('xb') as f:
        np.savez_compressed(f, **values)
    receipt = dict(study=758, plan=PLAN, source=SOURCE, code=code, seed=758, families=families,
                   support_histogram=np.bincount(np.count_nonzero(values['degree'], axis=1), minlength=5).tolist(),
                   files={path.name:digest(path)})
    with (folder/'issued.json').open('x') as out:
        print(json.dumps(receipt, indent=2, allow_nan=False), file=out)
    print('issued.json', digest(folder/'issued.json'))


if __name__ == '__main__':
    issue(Path(sys.argv[1]).resolve())
