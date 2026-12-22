"""One-sided microscopy features for a 30-minute forecast."""
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage
from scipy.spatial.distance import cdist
from skimage.feature import peak_local_max
from skimage.measure import regionprops_table
from skimage.segmentation import watershed
import tifffile


def segment(pixels, diameter):
    """Use a fixed physical scale per microscope and only the current image."""
    smooth = ndimage.gaussian_filter(pixels.astype('f'), diameter / 15)
    background = np.median(smooth)
    contrast = np.percentile(smooth, 99) - background
    if contrast <= 0:
        return np.empty((0, 7))
    signal = (smooth - background) / contrast
    mask = ndimage.binary_fill_holes(signal > .32)
    distance = ndimage.distance_transform_edt(mask)
    centers = peak_local_max(distance, min_distance=round(.58*diameter),
                             threshold_abs=.20*diameter, exclude_border=False)
    if not len(centers):
        return np.empty((0, 7))
    seeds = np.zeros(mask.shape, np.int32)
    seeds[tuple(centers.T)] = np.arange(1, len(centers)+1)
    labels = watershed(-distance, seeds, mask=mask)
    props = regionprops_table(labels, intensity_image=signal,
                              properties=['area', 'centroid', 'mean_intensity',
                                          'major_axis_length', 'minor_axis_length'])
    area = props['area'] / diameter**2
    keep = (area > .18) & (area < 2.2)
    xy = np.column_stack([props['centroid-0'], props['centroid-1']])[keep] / diameter
    edge = np.minimum(xy, np.array(mask.shape)/diameter-xy).min(1)
    distances = cdist(xy, xy)
    np.fill_diagonal(distances, np.inf)
    near = distances.min(axis=1, initial=6)
    elongation = np.log(props['major_axis_length']/np.maximum(1, props['minor_axis_length']))
    return np.column_stack([xy, np.log(area[keep]), np.log(props['mean_intensity'][keep]),
                            elongation[keep], np.minimum(edge, 5), near])


def match(a, b):
    """Mutual nearest detection under location and appearance, or -1."""
    ids = np.full(len(a), -1, int)
    if len(a) and len(b):
        loc = cdist(a[:, :2], b[:, :2])
        cost = loc**2 + .25*cdist(a[:, 2:4], b[:, 2:4])**2
        j = cost.argmin(1)
        keep = (cost.argmin(0)[j] == np.arange(len(a))) & (loc[np.arange(len(a)), j] <= 1.4)
        ids[keep] = j[keep]
    return ids


def predictors(hist):
    # Rows are ordered oldest to newest. A translation of a whole movie cancels.
    change = np.diff(hist[:, :, :5], axis=1)
    velocity = change[:, :, :2]
    speed = np.linalg.norm(velocity, axis=2)
    sep = cdist(hist[:, -1, :2], hist[:, -1, :2])
    weights = np.exp(-.5 * (sep / 2)**2)
    np.fill_diagonal(weights, 0)
    weights /= np.maximum(weights.sum(1, keepdims=True), 1.e-8)
    local = weights @ velocity[:, -1]
    flow = np.broadcast_to(np.median(velocity[:, -1], axis=0), local.shape)
    directions = np.concatenate([velocity, local[:, None], flow[:, None]], axis=1)
    # Approximate integrated fluorescence by adding the two log measurements.
    mass = change[:, :, 2] + change[:, :, 3]
    x = np.column_stack([hist[:, -1, 2:], change[:, :, 2:].reshape(len(hist), -1), speed,
                         mass, hist[:, -1, 2:5] - hist[:, :-1, 2:5].mean(axis=1),
                         np.linalg.norm(local, axis=1), (velocity[:, -1]*local).sum(1),
                         np.linalg.norm(velocity.mean(1), axis=1)])
    return x, directions


def examples(frames):
    """Retain broken future tracks for the link task. Never backfill missing past."""
    pairs = [match(a, b) for a, b in zip(frames, frames[1:])]
    rows = []
    for t in range(3, len(frames)-1):
        ids = np.arange(len(frames[t-3]))[:, None]
        for j in range(t-3, t):
            ids = np.column_stack([ids, pairs[j][ids[:, -1]]])
            ids = ids[ids[:, -1] >= 0]
        if not len(ids):
            continue
        hist = np.stack([frames[t-3+j][ids[:, j]] for j in range(4)], axis=1)
        x, direction = predictors(hist)
        nxt = pairs[t][ids[:, -1]]
        known = nxt >= 0
        target = np.full((len(nxt), 4), np.nan)
        target[:, 3] = known
        target[known, :3] = (frames[t+1][nxt[known]][:, [2, 0, 1]]
                             - hist[known, -1][:, [2, 0, 1]])
        rows.append((np.full(len(ids), t), ids[:, -1], x, direction, target))
    if not rows:
        raise ValueError('No eligible observations')
    return dict(zip(('clock', 'index', 'x', 'direction', 'target'),
                    map(np.concatenate, zip(*rows))))


def extract(root, site, key):
    if site == 'Colorado':
        def load(t):
            frame = tifffile.imread(root/site/f'{key}_F0001_T{t+1:04d}_Z0001_C01.tif')
            assert frame.shape == (1900, 1900)
            return frame[::2, ::2]
    else:
        movie = tifffile.memmap(root/site/f'{key}_C1.tif', mode='r')
        assert movie.shape[0] >= 37 and movie.shape[1:] == (1024, 1024)
        def load(t):
            return movie[t*3]
    frames = [segment(load(t), 30) for t in range(13)]
    with (root/'features'/f'{key}.npz').open('xb') as f:
        np.savez(f, **examples(frames), counts=list(map(len, frames)))


if __name__ == '__main__':
    extract(Path(sys.argv[1]), *sys.argv[2:])
