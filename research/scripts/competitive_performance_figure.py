"""Show paired H1 forecasts and the registered mean difference for the same interventions."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from competitive_crispri import load


def plot(results, destination):
    project = load(results / 'competitive_crispri_conditioned_scores.json.gz')['scores']['selected_scaled']
    comparator = load(results / 'competitive_arc_reference_scores.json.gz')['scores']['official_100']['linear_other_150']
    other = {row['target']: row for row in comparator['rows']}
    rows = project['rows']
    if len(rows) != len(other) or sorted(row['target'] for row in rows) != sorted(other):
        raise ValueError('The methods were scored on different interventions')
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.65))
    fig.subplots_adjust(left=.095, right=.98, bottom=.22, top=.80, wspace=.30)
    fig.suptitle('RNA forecasts for the same 100 H1 perturbations', x=.095, ha='left', fontsize=16, weight='bold', y=.975)
    fig.text(.095,.873, 'Each dot is one held intervention, scored on 12,708 downstream genes.', fontsize=10)
    for i, (key, title, better) in enumerate([('correlation','Profile correlation',1), ('mae','Mean absolute error',-1)]):
        ax = axes[i]
        x = np.array([other[r['target']][key] for r in rows])
        y = np.array([r[key] for r in rows])
        win = better*(y-x) > 0
        bounds = np.array([min(x.min(),y.min()), max(x.max(),y.max())])
        bounds += np.array([-1,1]) * .05 * np.ptp(bounds)
        ax.plot(bounds, bounds, color='#57656a', ls='--', lw=1)
        for take, color in [(~win,'#b5714d'), (win,'#137f87')]:
            ax.scatter(x[take], y[take], s=23, color=color, alpha=.79, edgecolors='white', linewidths=.35)
        ax.set(xlabel='Liu bilinear model', ylabel='H1-conditioned model', xlim=bounds, ylim=bounds)
        ax.set_title(title + ('  ↑' if better==1 else '  ↓'), loc='left', fontsize=11.5, weight='bold')
        ax.text(.045,.945,f'{win.sum()} / {len(rows)} improved',transform=ax.transAxes,fontsize=10,va='top',color='#065d62')
        ax.spines[['top','right']].set_visible(False)
        ax.grid(alpha=.13)
    fig.text(.095,.045,'Dashed line shows equal performance. Teal points favor the H1-conditioned model.', fontsize=9)
    fig.savefig(destination, dpi=180, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    plot(args.results, args.output)
