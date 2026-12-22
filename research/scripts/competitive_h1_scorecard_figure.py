"""Compare complete, fixed H1 expression profiles on the three historical Arc endpoints."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from competitive_crispri import load


def plot(results, destination, additional):
    historical = load(results / 'competitive_luan_des_verified.json.gz')
    specialized = load(results / 'competitive_de_rank_test.json.gz')
    names = ['Luan V5 (published)', 'Project identity model', 'Project DE model']
    summaries = [historical['methods'][k]['summary'] for k in ('Luan_V5', 'centered_tail')]
    summaries += [specialized['models'][specialized['selected']['physical']]['summary']]
    joint = load(results / 'competitive_de_rank_joint_test.json.gz')
    names.append('Project combined model')
    summaries.append(joint['models'][joint['selected']['physical']]['summary'])
    population = load(results / 'competitive_population_joint_test.json.gz')['summary']['signed25_empirical']
    names.append('Project simulated cells')
    summaries.append(dict(population, historical_anchor_score=population['aggregate']))
    names.append('Liu (same donors)')
    summaries.append(historical['methods']['liu_six_calibrated_selected_gain']['summary'])
    for label, filename, group, method in additional:
        names.append(label)
        summaries.append(load(results / filename)[group][method]['summary'])
    colors = ['#5b697a', '#187867', '#ba6b32', '#366db0', '#683a84', '#859562'][: len(names)]
    endpoints = [
        ('historical_anchor_score', 'Combined score ↑', 0.5),
        ('pds', 'Perturbation identity ↑', 1.05),
        ('des', 'Changed genes ↑', 0.52),
        ('mae', 'Expression error ↓', 0.45),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(12.2, 3.9 + 0.30 * (len(names) - 3)), sharey=True)
    fig.subplots_adjust(left=0.17, right=0.985, top=0.72, bottom=0.225, wspace=0.22)
    fig.suptitle(
        'How the models compare on the same 100 H1 perturbations',
        x=0.035,
        ha='left',
        y=0.965,
        fontsize=17,
        weight='bold',
        color='#142f3e',
    )
    fig.text(
        0.035,
        0.826,
        'Each row uses one model output for every endpoint. Liu uses the same six donor screens as the project.',
        fontsize=10,
    )
    position = np.arange(len(names))
    for ax, (key, title, limit) in zip(axes, endpoints):
        values = [s[key] for s in summaries]
        axis_limit = max(limit, 1.28 * max(values))
        ax.barh(position, values, height=0.53, color=colors, zorder=3)
        for i, v in enumerate(values):
            ax.text(v + 0.012 * axis_limit, i, f'{v:.3f}', va='center', fontsize=9, color='#152c37')
        ax.set(xlim=(0, axis_limit), yticks=position, yticklabels=names, ylim=(len(names) - 0.5, -0.5))
        ax.set_title(title, fontsize=11, loc='left', pad=12, weight='bold')
        ax.grid(axis='x', color='#dde4e4', lw=0.7, zorder=0)
        ax.spines[['top', 'right', 'bottom', 'left']].set_visible(False)
        ax.tick_params(axis='both', length=0, labelsize=9)
        ax.tick_params(axis='y', pad=8)
    fig.text(
        0.035,
        0.08,
        'Retrospective evaluation of the public 2025 data. Project forecasts use a processed donor atlas released in 2026.',
        fontsize=9,
        color='#415860',
    )
    fig.savefig(destination, dpi=180, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument(
        '--add', action='append', nargs=4, default=[], metavar=('LABEL', 'FILE', 'GROUP', 'METHOD')
    )
    args = parser.parse_args()
    plot(args.results, args.output, args.add)
