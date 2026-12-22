"""Plot measured paired effects of removing and refitting the adapted component."""
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


def render(report, destination):
    mpl.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.spines.left': False, 'axes.edgecolor': '#a0a9b0',
                         'text.color': '#172b38', 'axes.labelcolor': '#172b38',
                         'xtick.color': '#43545d', 'ytick.color': '#172b38'})
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.2, 5.85), gridspec_kw={'width_ratios': [1.32, 1]})
    fig.subplots_adjust(left=.095, right=.965, bottom=.22, top=.75, wspace=.28)
    fig.text(.028, .925, 'Contribution of the adapted network to protein recovery', size=18, weight='bold')
    fig.text(.028, .868, 'A positive difference means lower error with the network than with the refit excluding it.', size=11)
    left.set_title('A    Mean gain by marker', loc='left', pad=12, weight='bold')
    right.set_title('B    Individual donors', loc='left', pad=12, weight='bold')
    for axis in (left, right):
        axis.set_axisbelow(True)
        axis.grid(axis='x', color='#e2e8eb', lw=.8)
        axis.axvline(0, color='#647883', lw=1.15, zorder=1)
        axis.set_xlim(-2, 17)
        axis.set_xticks([0, 4, 8, 12, 16])
        axis.tick_params(axis='y', length=0, pad=9)
        axis.set_xlabel('Reduction in distribution error (× 1,000)', labelpad=8)
    names = report['markers'] + ['Overall']
    left.set_yticks(range(len(names)), labels=names)
    left.set_ylim(len(names)-.48, -.6)
    left.axhline(6.5, color='#c9d2d7', lw=1)
    left.get_yticklabels()[-1].set_weight('bold')
    right.set_ylim(-2, 102)
    right.set_yticks([0, 25, 50, 75, 100], labels=['0%', '25%', '50%', '75%', '100%'])
    right.set_ylabel('Percentile within study')
    for site, color, shape, shift in [('Oxford', '#08685f', 'o', -.16), ('Cambridge', '#a14411', 'D', .16)]:
        row = report['sites'][site]
        delta = np.asarray(row['donor_gains'])*1000
        summary = row['paired']
        points = [summary.get(name, summary['overall']) for name in names]
        centers = np.array([s['gain'] for s in points])*1000
        np.testing.assert_allclose(centers, np.r_[delta.mean(0), delta.mean()], atol=1e-10)
        low, high = np.asarray([s['interval95'] for s in points]).T*1000
        left.errorbar(centers, np.arange(len(names))+shift, xerr=[centers-low, high-centers],
                      fmt=shape, capsize=2, color=color, markersize=5, elinewidth=1.6)
        gains = np.sort(delta.mean(1))
        count = int((gains > 0).sum())
        assert count == summary['overall']['wins'] and -2 < gains.min() and gains.max() < 17
        y = 100*(np.arange(len(gains))+.5)/len(gains)
        right.scatter(gains, y, s=19, c=color, marker=shape, linewidth=0,
                      label=f'{site}   {count} of {len(gains)} improved')
    right.legend(loc='lower right', frameon=False, handletextpad=.25, fontsize=9)
    fig.text(.028, .055, 'Intervals show paired 95% donor bootstrap limits. Each donor contributes 768 held cells. '
             'The comparison uses identical calibration inputs.', size=9.4)
    fig.savefig(destination, dpi=168)
    plt.close(fig)


if __name__ == '__main__':
    render(json.loads(Path('results/repeat_panel_component.json').read_text()),
           'docs/repeat_panel_component.png')
