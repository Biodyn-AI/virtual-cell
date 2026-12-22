"""915. Draw paired CD4 training episodes from the study 372 historical bank."""
import hashlib
from io import BytesIO
from pathlib import Path

import numpy as np


BANK = Path('/Volumes/EXTERNAL_USB/Code/virtual-human-cell/analyses/2026-12-17-five-training-expansion/training.npz')
PIN = '7365bdab06031e7496b0be91942a06f2a8f397f1716ef2819047aec8bbcd8d82'


def load():
    """Group all original blocks by source and owner, including zero-count cells."""
    body = BANK.read_bytes()
    if hashlib.sha256(body).hexdigest()!=PIN:
        raise ValueError('Study 372 training SHA-256 mismatch')
    with np.load(BytesIO(body),allow_pickle=False) as archive:
        x,y = archive['x'],archive['y']
        source,owners = archive['source'],archive['owners']
        mass = np.bincount(owners,weights=archive['weights'])
        np.testing.assert_allclose(mass,archive['mass'],rtol=1.e-12,atol=0.)
    # Source and owner indices are for sampling only. The first five inputs
    # are CD3, CD25, CD27, CD127 and CD279. Only CD8 joins them from y.
    bank = []
    for lab in np.unique(source):
        group = []
        for owner in np.unique(owners[source==lab]):
            rows = owners==owner
            visible = np.concatenate((x[rows],y[rows,:,1:2]),axis=-1)
            group.append((visible,y[rows,:,0],mass[owner]))
        bank.append(group)
    return bank


def draw(rng,bank,size=6):
    """Sample a source, distinct weighted specimens and one full block per specimen."""
    group = bank[rng.integers(len(bank))]
    mass = np.array([owner[2] for owner in group])
    indices = rng.choice(len(group),size,replace=False,p=mass/mass.sum())
    x = np.empty((size,256,6),dtype=np.float32)
    y = np.empty((size,256),dtype=np.float32)
    for i,j in enumerate(indices):
        visible,cd4,_ = group[j]
        block = rng.integers(len(cd4))
        order = rng.permutation(256)
        x[i],y[i] = visible[block,order],cd4[block,order]
    return x,y
