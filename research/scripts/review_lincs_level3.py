"""Recompute dose/time RNA errors from individual LINCS landmark wells."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
FROZEN = '4361a40815ba86bba1e6cc740c8ffa794ef6f8c072e5c89361363ef31391d747'
JUNE = 'de66100cad70b5ac2213825edb2b850d04713b37421de0cecaeda4ad6453740d'


def observations(design, readings, excluded):
    genes = design['gene_to_entrez']
    coverage = set(readings[next(iter(genes.values()))])
    if any(set(readings[entrez]) != coverage for entrez in genes.values()):
        raise ValueError('Unequal physical well coverage across genes')
    allowed = coverage - excluded
    curves = {gene: {} for gene in genes}
    used = {}
    for hour in design['hours']:
        for dose in design['doses_uM']:
            plate_values = {gene: [] for gene in genes}
            controls_per_plate = {}
            for plate, roster in design['plates'].items():
                if roster['hours'] != hour:
                    continue
                treated = roster['drug'][str(dose)]
                if treated not in allowed:
                    continue
                controls = [well for well in roster['DMSO'] if well in allowed]
                if not controls:
                    raise ValueError('Drug well with no eligible same-plate control ' + treated)
                controls_per_plate[plate] = len(controls)
                for gene, entrez in genes.items():
                    abundance = readings[entrez]
                    contrast = abundance[treated] - median(abundance[well] for well in controls)
                    plate_values[gene].append(contrast)
            if not controls_per_plate:
                raise ValueError('No eligible plates at a registered condition')
            for gene, replicates in plate_values.items():
                curves[gene][hour, dose] = median(replicates)
            used[f'{hour}:{dose}'] = controls_per_plate
    return curves, used


def summarize_panel(observations_by_gene, forecasts, panel, conditions):
    arms = sorted(next(iter(forecasts[str(conditions[0][0])][str(conditions[0][1])]['log2_vs_untreated'].values())))
    absolute_errors = {}
    for gene in panel:
        absolute_errors[gene] = {arm: mean(abs(observations_by_gene[gene][hour, dose] -
                forecasts[str(hour)][str(dose)]['log2_vs_untreated'][gene][arm]) for hour, dose in conditions)
                for arm in arms}
    return dict(mae={arm: mean(errors[arm] for errors in absolute_errors.values()) for arm in arms},
                wins={arm: sum(errors[arm] < errors['constant'] for errors in absolute_errors.values()) for arm in arms},
                per_gene_mae=absolute_errors, n_genes=len(panel), n_conditions=len(conditions))


def evaluate(design, readings, excluded):
    curves, plate_counts = observations(design, readings, excluded)
    clocks = [(h, dose) for h in design['hours'] for dose in design['doses_uM']]
    panels = {'all': design['native_genes'], 'persistent': design['persistent'], 'MYC': ['MYC']}
    windows = {'all': clocks, **{str(h)+'h': [(k, d) for k, d in clocks if k == h] for h in design['hours']}}
    summaries = {window: {name: summarize_panel(curves, design['forecasts'], group, conditions)
                          for name, group in panels.items()} for window, conditions in windows.items()}
    return dict(summaries=summaries, plates=plate_counts,
                log2_vs_plate_vehicle={g: {f'{h}:{d}': x for (h, d), x in c.items()} for g, c in curves.items()})


def read_archive(path, expected=None):
    body = path.read_bytes()
    digest = sha256(body).hexdigest()
    if expected is not None and digest != expected:
        raise ValueError('Archive hash differs for ' + str(path))
    return json.loads(gzip.decompress(body)), digest


def review(june_path, later_path=None, canonical_path=None):
    design, freeze_sha = read_archive(ROOT/'results/lincs_gefitinib_dose_forecast.json.gz', FROZEN)
    june, june_sha = read_archive(june_path, JUNE)
    analyses = {'june_primary': evaluate(design, june['genes'], set())}
    checks = {}
    digests = {'forecast': freeze_sha, 'june_landmarks': june_sha}
    if canonical_path:
        official, digests['canonical'] = read_archive(canonical_path)
        for window, panels in analyses['june_primary']['summaries'].items():
            for name, independent in panels.items():
                canonical = official['analyses']['primary']['summaries'][window][name]['scores']
                for arm, actual in independent['mae'].items():
                    diff = abs(actual-canonical[arm]['mae'])
                    if diff > 1e-12 or canonical[arm]['n'] != independent['n_genes'] or canonical[arm]['wins'] != independent['wins'][arm]:
                        raise ValueError('Mismatch in canonical gene errors or accounting')
                    checks[f'{window}:{name}:{arm}'] = diff
    later_wells = {}
    if later_path:
        later, digests['broad_landmarks'] = read_archive(later_path)
        info = later['sources']['instinfo']['kept']
        retained = set(info)
        missing = set(june['sources']['wells'])-retained
        flagged = {well for well, row in info.items() if row['qc_pass'] == '0'}
        if any(row['qc_pass'] not in {'0', '1'} for row in info.values()):
            raise ValueError('Unrecognized sample QC status')
        # Identical physical wells isolate reprocessing from changes in sample coverage.
        analyses['june_2020_wells'] = evaluate(design, june['genes'], missing)
        analyses['broad_2020'] = evaluate(design, later['genes'], set())
        analyses['june_2020_pass'] = evaluate(design, june['genes'], missing | flagged)
        analyses['broad_2020_pass'] = evaluate(design, later['genes'], flagged)
        later_wells = dict(missing=sorted(missing), failed_qc=sorted(flagged))
    return dict(analyses=analyses, input_sha256=digests, canonical_abs_difference=checks,
                later_wells=later_wells, reviewer_sha256=sha256(Path(__file__).read_bytes()).hexdigest())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('june', type=Path)
    cli.add_argument('output', type=Path)
    cli.add_argument('--later', type=Path)
    cli.add_argument('--canonical', type=Path)
    args = cli.parse_args()
    got = review(args.june, args.later, args.canonical)
    packed = gzip.compress(json.dumps(got, sort_keys=True, allow_nan=False, separators=(',', ':')).encode(), mtime=0)
    if args.output.exists() and args.output.read_bytes() != packed:
        raise ValueError('Different review already present')
    args.output.write_bytes(packed)
    print(sha256(packed).hexdigest(), len(got['canonical_abs_difference']), 'canonical MAEs reconciled')
