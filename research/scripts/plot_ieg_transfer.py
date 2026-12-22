"""Draw the deposited observations and frozen forecasts for two RNA and one protein study."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results'


def main():
    golan = json.loads((OUT / 'golan_lavi_fos_myc_score.json').read_bytes())['assays']
    amit = json.loads((OUT / 'gse6784_fos_myc_score.json').read_bytes())
    plt.rcParams.update({'font.size': 9})
    fig, panels = plt.subplots(2, 3, figsize=(10, 5.6), layout='constrained')
    for row, gene in enumerate(('MYC', 'FOS')):
        for col, (study, assay, source, times) in enumerate((
                ('Zeisel', 'RNA', golan['rna'][gene], golan['rna'][gene]['minutes']),
                ('Amit', 'RNA', amit['genes'][gene], amit['minutes']),
                ('Golan-Lavi', 'protein', golan['protein'][gene], golan['protein'][gene]['minutes']))):
            ax = panels[row, col]
            hours = np.asarray(times)/60.
            old = source['scores']['native']['predicted_poststim_log2_fold']
            candidate = source['scores']['myc_only' if gene == 'MYC' else 'fos_only']['predicted_poststim_log2_fold']
            color = '#087e73' if gene == 'MYC' else '#ae4c24'
            ax.axhline(0., color='#c4ccd1', linewidth=.7)
            ax.plot(hours, [0., *old], color='#596777', linestyle='--', linewidth=1.7)
            ax.plot(hours, [0., *candidate], color=color, linewidth=2)
            ax.plot(hours, source['observed_log2_fold'], 'o', color='#20272d', markersize=4)
            ax.set_xscale('symlog', linthresh=1., linscale=.75)
            ticks = [0, 1, 2, 4, 8] if assay == 'RNA' else [0, 1, 4, 12, 24, 48]
            ax.set_xticks(ticks, labels=ticks)
            ax.set_xlim(-.06, hours[-1]*1.08)
            ax.spines[['right', 'top']].set_visible(False)
            if row == 0:
                ax.set_title(f'{study} · {assay}', loc='left', fontweight='bold')
            if col == 0:
                ax.set_ylabel(f'{gene}   log₂ fold change')
            if row == 1:
                ax.set_xlabel('Hours after EGF')
    fig.legend(handles=[
        Line2D([], [], color='#20272d', marker='o', linestyle='none', label='Measured'),
        Line2D([], [], color='#596777', linestyle='--', label='Original gene response'),
        Line2D([], [], color='#087e73', label='MYC revision · selected'),
        Line2D([], [], color='#ae4c24', label='FOS revision · rejected')],
        loc='outside lower center', ncol=4, frameon=False)
    fig.savefig(ROOT / 'docs/MCF10A_EGF_GENE_TRANSFER.png', dpi=140)
    plt.close(fig)


if __name__ == '__main__':
    main()
