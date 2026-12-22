"""Within-culture indicators and reliability adjustment of the measured reference difference."""
import numpy as np


def indicators(x):
    """The pilot's 17 visible-only distances in fixed order for one culture."""
    if x.ndim != 2 or x.shape[1] != 8 or not np.isfinite(x).all():
        raise ValueError('Require eight finite visible measurements per well')
    spread = np.abs(x-np.median(x, axis=0))/np.array([3, 8, 6, 1, 2, 4, 2, 3])
    change = np.abs(x[:, 3:6])/np.array([1, 2, 4])
    drop = x[:, 1]-x[:, 2]
    offset = x[:, 2]-.5*x[:, 1]
    return np.column_stack((spread[:, :6], change, np.linalg.norm(spread[:, :3], axis=1),
                            np.linalg.norm(spread[:, 3:6], axis=1), np.linalg.norm(spread[:, :6], axis=1),
                            np.linalg.norm(spread[:, 6:], axis=1), np.linalg.norm(change, axis=1),
                            (x[:, 1:3].min(1) < 0).astype(float), np.abs(drop-np.median(drop))/5,
                            np.abs(offset-np.median(offset))/4))


def adjust(x, y):
    """Change in the prediction from two measured wells, in native acidification units."""
    if (x.shape != (2, 8) or y.shape != (2,) or not np.isfinite(x).all()
            or not np.isfinite(y).all()):
        raise ValueError('Require exactly two complete reference wells')
    drop = x[:, 1]-x[:, 2]
    rate = np.clip((y.mean()-x[:, 0].mean())/(30+abs(drop.mean())), 0., .3)
    residual = y-x[:, 0]-x[:, 3]-rate*(.5*drop+.25*x[:, 1])
    first, second = x[:, 4]**2
    return .1*(residual[0]-residual[1])*(second-first)/(2+first+second)
