"""Plate-specific calibration from measured single-agent controls alone."""
import csv

import numpy as np
import pandas as pd


def references(stream, ids):
    """Project only shared reference intensities from preidentified single-agent rows."""
    if (ids.ndim != 1 or ids.dtype.kind not in 'ui' or not len(ids)
            or ids.min() < 0 or np.any(ids[1:] <= ids[:-1])):
        raise ValueError('Require increasing single-agent record indices')
    reader = csv.reader(stream)
    names = next(reader)
    site, second, valid, control, zero = map(names.index, (
        'SCREENER', 'NSC2', 'VALID', 'CONTROLVALUE', 'TZVALUE'))
    refs = np.empty((len(ids), 2))
    j = 0
    for i, row in enumerate(reader):
        if i != ids[j]:
            continue
        if row[site] not in ('FF', 'FG') or row[second] or row[valid] != 'Y':
            raise ValueError('Not a valid single-agent row')
        refs[j] = [float(row[k]) if row[k] else np.nan for k in (control, zero)]
        j += 1
        if j == len(ids):
            return refs
    raise ValueError('Missing reference records')


def summaries(mono, query, places):
    """Match both drugs by lot, dose and units. Back off to the same experiment if needed."""
    if len(query) != len(places) or not query.index.is_unique:
        raise ValueError('Require one dose assignment per grid')
    study = ['experiment', 'line']
    keys = study + ['first', 'lot1', 'a', 'au']
    group = study + ['plate']
    # Compare each observed single with its median across plates in this experiment.
    mono = mono.dropna(subset=['growth']).copy()
    baseline = mono.groupby(keys, observed=True, sort=False).growth
    mono['shift'] = mono.growth - baseline.transform('median')
    mono['absolute'] = mono['shift'].abs()
    mono['repeated'] = (baseline.transform('size') > 1).astype(float)
    mono['reserve'] = 1 - mono.zero / mono.control.where(mono.control > 0)
    mono['elevated'] = (mono.growth > 120.).astype(float)
    positions = pd.MultiIndex.from_frame(query[group])
    same_study = pd.MultiIndex.from_frame(query[study])
    fields = {}
    for groups, index, prefix in [(study, same_study, 'run'), (group, positions, 'plate')]:
        local = mono.groupby(groups, observed=True, sort=False)
        stats = local[['growth','control','zero','reserve','shift','absolute']].median()
        stats[['repeated','elevated']] = local[['repeated','elevated']].mean()
        stats['n'] = local.size()
        matched = stats.reindex(index)
        for key in matched:
            if key in ('control','zero'):
                # Use log intensities to accommodate different assay units across runs.
                matched[key] = np.sign(matched[key]) * np.log1p(matched[key].abs())
            values = matched[key].to_numpy()
            fallback = fields.get('run_'+key, 0.) if key in ('growth','control','zero','reserve') else 0.
            fields[prefix+'_'+key] = np.where(np.isfinite(values), values, fallback)

    run = baseline.agg(['median','size','std'])
    local = mono.groupby(keys+['plate'], observed=True, sort=False).growth.median()
    for axis, drug, lot in [('a','first','lot1'), ('b','second','lot2')]:
        match = query[study+['plate']].copy()
        match['first'] = query[drug].to_numpy()
        match['lot1'] = places[lot].to_numpy()
        match['a'] = places[axis].to_numpy()
        match['au'] = places[axis+'u'].to_numpy()
        all_plates = run.reindex(pd.MultiIndex.from_frame(match[keys]))
        plate = local.reindex(pd.MultiIndex.from_frame(match[keys+['plate']])).to_numpy()
        median = all_plates['median'].to_numpy()
        if not np.isfinite(median).all():
            raise ValueError('Unmatched single-agent response')
        fields[axis+'_run'] = median
        fields[axis+'_plate'] = np.where(np.isfinite(plate), plate, median)
        fields[axis+'_present'] = np.isfinite(plate).astype(float)
        fields[axis+'_shift'] = fields[axis+'_plate'] - median
        fields[axis+'_count'] = all_plates['size'].to_numpy()
        fields[axis+'_spread'] = all_plates['std'].fillna(0.).to_numpy()
    return pd.DataFrame(fields, index=query.index)
