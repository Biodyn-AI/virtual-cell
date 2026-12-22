"""Show the paired change in held RNA-retention error for every pretrained estimator."""

import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
with gzip.open(root / 'results/repeat_sequence_pretrained_offsets.json.gz', 'rt') as source:
    sites = json.load(source)['sites']

rows = [
    ('kumo_large/median', 'Kumo Large median'),
    ('kumo_large/quantile_average', 'Kumo Large quantile average'),
    ('tabicl/mean', 'TabICLv2 mean'),
    ('tabicl/median', 'TabICLv2 median'),
    ('tabdpt/mean', 'TabDPT mean'),
    ('tabdpt/median', 'TabDPT median'),
    ('best_family', 'Best of all six'),
]
panels = [('Bethesda', 'Bethesda', '12 h'), ('Vienna_deeper', 'Vienna', '12 h'), ('Kyoto', 'Kyoto', '6 h')]
figure, axes = plt.subplots(1, 3, sharey=True, sharex=True, figsize=(10.2, 4.65))
figure.subplots_adjust(left=.245, right=.985, bottom=.22, top=.74, wspace=.14)
figure.suptitle('Does a physical decay equation improve RNA retention forecasts?',
                x=.03, y=.965, ha='left', fontsize=16, fontweight='semibold', color='#1f3038')
figure.text(.03, .86, 'Same early counts, sequence estimates and training genes for both versions of each model.',
            fontsize=10, color='#394c53')
for axis, (key, label, endpoint) in zip(axes, panels):
    panel = sites[key]['all']
    axis.set_title(f'{label}    {endpoint}  ·  {panel["genes"]:,} genes', fontsize=10, pad=10)
    axis.axvline(0, color='#64737c', linewidth=.9)
    axis.axhline(.55, color='#b6c1c6', linewidth=.7)
    for position, (method, _) in enumerate(reversed(rows)):
        comparison = panel['best_family'] if method == 'best_family' else panel['matched'][method]
        lower, upper = [bound * 100 for bound in comparison['interval']]
        color = '#283b47' if method == 'best_family' else '#176b70'
        axis.hlines(position, lower, upper, color=color, linewidth=1.6)
        axis.plot([lower, upper], [position, position], '|', color=color, markersize=6)
        axis.plot(comparison['gain'] * 100, position, 'D' if method == 'best_family' else 'o',
                  color=color, markersize=4.5)
    axis.tick_params(length=0, labelsize=9)
    axis.set_yticks(range(len(rows)), [label for _, label in reversed(rows)])
    axis.set_ylim(-.45, len(rows) - .55)
    axis.grid(axis='y', color='#e5ebee', linewidth=.55)
    axis.set_axisbelow(True)
    axis.spines[['left', 'right', 'top']].set_visible(False)
    axis.spines['bottom'].set_color('#a3b2b7')

figure.text(.59, .109, 'Reduction in mean absolute error (percentage points)', ha='center', fontsize=10)
figure.text(.03, .036, 'Positive values favor the physical equation. Bars show paired 95% chromosome-bootstrap intervals. '
            'The last row reselects both models in each draw.', fontsize=8.5, color='#394c53')
for extension in ('pdf', 'png'):
    figure.savefig(root / 'results/figures' / f'repeat_sequence_pretrained_offsets.{extension}', dpi=160)
plt.close(figure)
