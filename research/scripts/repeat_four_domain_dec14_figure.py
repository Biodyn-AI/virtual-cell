"""Recreate the December 14 eight-comparison scientific figure from signed results."""
import gzip
import json
from pathlib import Path


def values(folder):
    def read(key):
        with gzip.open(folder / ('repeat_' + key + '.json.gz'), 'rt') as stream:
            return json.load(stream)

    drug = read('nci_unmeasured')['scores']
    protein = read('surface_protein_scores')['sites']
    cycle = read('division_live_history')['scores']
    citrate = read('citrate_condensation_scores')['sites']
    for code, lab in [('FF', 'SRI'), ('FG', 'Pittsburgh')]:
        v = drug[code]
        yield ('Drug growth', lab, v['relative_gain'], *v['date']['relative_interval'])
    for code, lab in [('Novartis', 'Novartis'), ('FredHutch', 'Fred Hutch')]:
        v = protein[code]['primary']
        lo, hi = v['percent_uncertainty']['interval95']
        yield ('Surface proteins', lab, v['percent']/100, lo/100, hi/100)
    for code, lab in [('Clemson20', 'Clemson'), ('Granada', 'Granada')]:
        v = cycle[code]['primary']
        yield ('Division', lab, v['relative_gain'], *v['relative_interval'])
    for code in ('Michigan', 'Texas'):
        v = citrate[code]['all']['with_pairs']
        yield ('Citrate labeling', code, v['relative_gain'], *v['relative_interval'])


def plot(project):
    import matplotlib.pyplot as plt

    rows = list(values(project / 'results'))
    ink, muted, line, mark = '#182D3C', '#425C6A', '#D9E1E4', '#994327'
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'svg.fonttype': 'none',
                         'svg.hashsalt': 'human-cell-208'})
    fig = plt.figure(figsize=(12, 5.9))
    fig.text(.025, .925, 'Relative error reduction against the strongest tested alternative',
             fontsize=18, fontweight='bold', color=ink)
    fig.text(.025, .863, 'December 14  •  Each interval uses paired resampling with the rival reselected in every draw.',
             fontsize=11, color=muted)
    ax = fig.add_axes([.337, .16, .423, .59])
    trans = ax.get_yaxis_transform()
    ax.set_xlim(-40, 6)
    ax.set_ylim(7.5, -.5)
    ax.set_xticks([-40, -30, -20, -10, 0, 5], ['−40%', '−30%', '−20%', '−10%', '0', '+5%'])
    ax.tick_params(axis='x', labelsize=10, length=0, pad=7, colors=muted)
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(axis='x', linewidth=.7, color=line)
    ax.axvline(0, color=ink, linewidth=1.1)
    for position, title in [(-.738, 'Task'), (-.321, 'Laboratory'), (.005, 'Higher error'),
                            (.807, 'Lower error'), (1.085, 'Gain'), (1.205, 'Paired 95% interval')]:
        ax.text(position, -.97, title, transform=trans, va='center', color=muted,
                fontsize=10, fontweight='bold')
    for index, (domain, name, effect, lo, hi) in enumerate(rows):
        if index % 2 == 0:
            ax.plot([-.738, 1.51], [index-.5]*2, transform=trans, clip_on=False, lw=.8, color=line)
            ax.text(-.738, index, domain, color=ink, transform=trans, fontsize=11, va='center')
        ax.text(-.321, index, name, color=muted, transform=trans, fontsize=11, va='center')
        ax.plot([100*lo, 100*hi], [index]*2, color=mark, lw=2.2, solid_capstyle='round')
        ax.scatter(100*effect, index, color=mark, s=42, zorder=3)
        ax.text(1.15, index, f'{effect:+.2%}'.replace('-', '−'), color=ink, transform=trans,
                fontsize=11, ha='right', va='center')
        ax.text(1.515, index, f'[{lo:+.2%}, {hi:+.2%}]'.replace('-', '−'), color=ink,
                transform=trans, fontsize=10, ha='right', va='center')
    fig.text(.025, .041, 'Negative values favor the rival. Intervals describe each laboratory separately. Endpoints differ across tasks.',
             color=muted, fontsize=10)
    path = project / 'docs' / 'repeat_four_domain_dec14.svg'
    fig.savefig(path, metadata={'Date': None})
    path.write_text('\n'.join(line.rstrip() for line in path.read_text().splitlines()) + '\n')
    return fig


if __name__ == '__main__':
    plot(Path(__file__).resolve().parents[1])
