"""Describe the two count comparisons and the joint pattern comparison from saved scores."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path


SITES = ('CAVA', 'Immuno')
HEADER = [
    '| Site | References | Comparison | Best rival | Rank | Gain % [97.5% interval] | Wins | Serial lower |',
    '|---|---:|---|---|---:|---:|---:|---:|',
]


def estimate(point, bounds, *, suffix=''):
    def number(x):
        if not math.isfinite(x):
            raise ValueError('Nonfinite relative gain')
        return f'{x:+.3g}' if 0 < abs(x) < .001 else f'{x:+.3f}'

    text = 'undefined' if point is None else number(point) + suffix
    if bounds is None:
        return text + ' [undefined]'
    lo, hi = bounds['interval97_5']
    if lo > hi:
        raise ValueError('Reversed uncertainty interval')
    return f'{text} [{number(lo)}, {number(hi)}]'


def line(site, refs, label, stats):
    gains = stats['donor_gains_vs_point_rival']
    count, rank = stats['competitors'] + 1, stats['rank']
    if not 1 <= rank <= count or len(gains) != stats['donors']:
        raise ValueError('Incorrect rank or number of paired units')
    wins = sum(v > 0 for v in gains)
    if 'permutation_p' in stats:
        label += f" (p={stats['permutation_p']:.5g})"
    gain = estimate(stats['percent'], stats['percent_uncertainty'])
    lower = stats['serial_bootstrap_lower']
    serial = '—' if lower is None else f'{lower:+.5g}'
    return (f"| {site} | {refs} | {label} | `{stats['winner']}` | {rank}/{count:,} | "
            f"{gain} | {wins}/{len(gains)} | {serial} |")


def balanced(row, contrast):
    """The cost report retains the percentage interval for this fixed comparison."""
    fixed = row['primary']['every_fixed_rival']['balanced']
    if (contrast['rival'] != 'balanced' or not math.isclose(fixed['gain'], contrast['gain'], abs_tol=1e-12)
            or sum(contrast[k] for k in ('wins', 'ties', 'losses')) != len(row['donors'])):
        raise ValueError('Balanced comparison differs from the original field')
    return dict(winner='balanced', competitors=1, rank=1 + int(contrast['gain'] < 0),
                donors=len(row['donors']), donor_gains_vs_point_rival=contrast['donor_gains'],
                percent=contrast['gain_percent'], percent_uncertainty=contrast['gain_percent_uncertainty'],
                serial_bootstrap_lower=None)


def render(full, short, cost, pattern):
    paired = json.loads(cost.read_bytes())
    if (not paired['supplementary'] or paired['protocols'] != {'full': 219, 'short': 220}
            or set(paired['sites']) != set(SITES)):
        raise ValueError('Wrong supplementary comparison')
    tables = {'matched': HEADER.copy(), 'pattern': HEADER.copy()}
    groups, costs = {}, []
    for path, protocol, budget, refs in [(full, 219, 'full', 128), (short, 220, 'short', 16),
                                         (pattern, 221, 'pattern', 128)]:
        nominee = 'pattern' if protocol == 221 else 'matched'
        if nominee == 'matched':
            with path.open('rb') as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() != paired['verified'][budget+'/scores.json.gz']:
                    raise ValueError('Different score file used in the budget analysis')
        with gzip.open(path) as stream:
            report = json.load(stream)
        if (report['protocol'] != protocol or report['nominee'] != nominee
                or set(report['sites']) != set(SITES)):
            raise ValueError('Different protocol, nominee or cohorts')
        if protocol == 219:
            issued, auth = report['issued'], report['authorization']
        if nominee == 'matched':
            if (report['budget'] != budget or report['reference_cells'] != refs
                    or report['issued'] != issued or report['authorization'] != auth):
                raise ValueError('Different budget or release')
        elif report['parent'] != issued or report['released'] != auth['utc']:
            raise ValueError('Different pattern parent study')

        for site in SITES:
            row, pair = report['sites'][site], paired['sites'][site]
            if (row['donors'] != pair['donors'] or groups.setdefault(site, row['pools']) != row['pools']
                    or len(row['pools']) != len(row['donors'])):
                raise ValueError('Different people or technical groups')
            panels = {'All': row['primary']}
            if nominee == 'matched':
                panels['Public and conventional'] = row['conventional']
                panels['Balanced'] = balanced(row, pair['within'][budget]['balanced'])
            else:
                panels.update({key.title(): row[key] for key in ('recombined', 'factorized', 'independent')})
            panels['Assignment'] = row['assignment']
            panels['Equal group weights'] = row['batch']
            tables[nominee].extend(line(site, refs, label, stats) for label, stats in panels.items())
        # Each archive includes all marker-by-participant scores and tens of thousands of rivals.
        del report, row, panels

    for site in SITES:
        pair = paired['sites'][site]
        stats = pair['costs']['matched']
        if sum(stats[k] for k in ('wins_16', 'wins_128', 'ties')) != len(pair['donors']):
            raise ValueError('Incorrect budget win counts')
        cost_text = estimate(stats['cost_percent'], stats['cost_percent_uncertainty'], suffix='%')
        costs.append(f"- **{site}** {cost_text}. Lower loss with 16 references for {stats['wins_16']} people "
                     f"and with 128 for {stats['wins_128']}. Ties {stats['ties']}.")
    return '\n'.join([
        'Positive gain means lower mean loss for the nominee relative to the named rival. '
        'Ranks include the nominee. Wins count people with lower loss than the displayed rival. '
        'Equal group weights use plates for CAVA and pools for Immuno, with each group counting once.',
        '', 'The 97.5% paired bootstrap intervals reselect the best rival in each draw for multi-method fields. '
        'Serial lower bounds use absolute loss units. The supplementary balanced comparison has no recorded '
        'serial bound. Assignment compares against random cell assignments within each participant.',
        '', '## Matched forecasts of six antibody counts', '',
        'The public and conventional field includes 39 individual methods and 741 equal-weight pairs.',
        '', *tables['matched'], '',
        '### Change in matched loss with 16 references', '',
        'Positive cost means higher loss relative to 128 references on the same cells. '
        'The two budgets use different expert sets. Brackets show 97.5% paired intervals.', '',
        *costs, '', '## Joint pattern forecasts', '',
        'The secondary endpoint uses multiclass Brier loss for 64 combinations of six above-cutoff indicators '
        'in the same participants.', '', *tables['pattern'], ''])


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('full', 'short', 'cost', 'pattern'):
        cli.add_argument(name, type=Path)
    cli.add_argument('--out', type=Path)
    args = cli.parse_args(argv)
    if args.out and args.out.exists():
        raise FileExistsError(args.out)
    text = render(args.full, args.short, args.cost, args.pattern)
    if args.out:
        with args.out.open('x') as stream:
            stream.write(text)
    else:
        print(text, end='')


if __name__ == '__main__':
    main()
