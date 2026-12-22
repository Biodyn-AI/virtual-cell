"""Compare a frozen ERK forecast with five same-time Gross 2022 RPPA contrasts."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from urllib.request import urlopen


HOURS = (1, 4, 8, 24, 48)
TARGET = 'MAPK_pT202_Y204'
MIRROR = ('https://raw.githubusercontent.com/cerdem12/MOBILE/'
          'ed4372f4856aa1eb1babe8bcd684fee966d62a42/data/rawfiles/')
MATRIX_URL = MIRROR + 'MDD_RPPA_Level4.csv'
MATRIX_SHA256 = '5fac2f048921e384be2a582da4d140dad00077d89c375ba10e3529fcaafd760b'
MATRIX_SIZE = 220940


def observed_contrasts(matrix_text, target=TARGET):
    """Level 4 already contains medians of replicate log2 loading-normalized signals."""
    reader = csv.reader(io.StringIO(matrix_text, newline=''), strict=True)
    header = next(reader, [])
    expected = {f'{group}_{time}' for time in HOURS for group in ('EGF', 'PBS')}
    if not header or header[0] != 'antibody' or len(header) != len(set(header)) or not expected.issubset(header):
        raise ValueError('Missing or nonunique RPPA column')
    values = None
    for row in reader:
        if len(row) != len(header):
            raise ValueError('RPPA row width')
        if row[0] != target:
            continue
        if values is not None:
            raise ValueError('Duplicate RPPA antibody row: ' + target)
        # Convert only EGF and PBS values for this single antibody.
        values = {label: float(row[header.index(label)]) for label in expected}
    if values is None or not all(math.isfinite(x) for x in values.values()):
        raise ValueError('Missing or nonfinite RPPA measurement: ' + target)
    return [values[f'EGF_{time}'] - values[f'PBS_{time}'] for time in HOURS]


def direction(value):
    return 'up' if value > 0 else 'down' if value < 0 else 'unchanged'


def compare(observed, predicted_log2, conditional_bounds):
    """Five equally weighted times in log2 units. Envelope membership is descriptive."""
    if not all(len(items) == len(HOURS) for items in (observed, predicted_log2, conditional_bounds)):
        raise ValueError('Expected five time points')
    points = []
    for hour, measurement, prediction, (lower, upper) in zip(HOURS, observed, predicted_log2, conditional_bounds):
        if not all(math.isfinite(x) for x in (measurement, prediction, lower, upper)) or not lower <= prediction <= upper:
            raise ValueError('Finite bounds enclosing double-only prediction required')
        points.append(dict(hours=hour, observed_log2=measurement, observed_fold=2.0**measurement,
                           double_only_log2=prediction, double_only_fold=2.0**prediction,
                           observed_direction=direction(measurement), model_direction=direction(prediction),
                           direction_agrees=direction(measurement) == direction(prediction),
                           absolute_error_log2=abs(prediction-measurement),
                           conditional_fold_range=[2.0**lower, 2.0**upper],
                           in_conditional_envelope=lower <= measurement <= upper))
    mae = math.fsum(p['absolute_error_log2'] for p in points) / len(HOURS)
    null_mae = math.fsum(abs(x) for x in observed) / len(HOURS)
    return dict(timepoints=points, mae_log2=mae, no_change_mae_log2=null_mae,
                improvement_over_no_change_log2=null_mae-mae,
                direction_agreement_count=sum(p['direction_agrees'] for p in points))


def forecast_points(forecast):
    if forecast['time_hours'] != [0, *HOURS]:
        raise ValueError('Six ordered forecast times including baseline required')
    primary = forecast['log2_D_EGF_over_PBS']
    envelope = forecast['mono_recognition_outer_log2']
    lower, upper = envelope['lower'], envelope['upper']
    if any(len(values) != len(HOURS)+1 for values in (primary, lower, upper)):
        raise ValueError('Six forecast values per field required')
    for prediction, low, high in zip(primary, lower, upper):
        if not all(math.isfinite(x) for x in (prediction, low, high)) or not low <= prediction <= high:
            raise ValueError('Invalid forecast envelope')
    # The zero-hour forecast has no matched RPPA time point.
    return primary[1:], list(zip(lower[1:], upper[1:]))


def score_locked(forecast_bytes, forecast_sha256):
    if hashlib.sha256(forecast_bytes).hexdigest() != forecast_sha256:
        raise ValueError('Forecast checksum mismatch')
    predicted, bounds = forecast_points(json.loads(forecast_bytes))
    with urlopen(MATRIX_URL, timeout=45) as response:
        body = response.read(MATRIX_SIZE+1)
    if len(body) != MATRIX_SIZE or hashlib.sha256(body).hexdigest() != MATRIX_SHA256:
        raise ValueError('RPPA matrix length or checksum mismatch')
    assessment = compare(observed_contrasts(body.decode('utf-8')), predicted, bounds)
    return dict(
        matrix_URL=MATRIX_URL, matrix_sha256=MATRIX_SHA256,
        official_file='syn20573132.1', official_md5='98eb67894b8a5940ba36b1bd9a005f85',
        study='Gross et al. 2022, doi:10.1038/s42003-022-03975-9',
        model_study_reuse='SPARCED Figure 5e previously used the same LINCS RPPA resource',
        specimen_metadata='Supplementary Data 23, doi:10.1038/s42003-022-03975-9',
        groups='single-ligand EGF 10 ng/mL vs same-time PBS; collection C1; replicates A/B/C',
        EGF_specimen_IDs=[['sid'+str(i) for i in range(start, start+3)] for start in (95,98,101,104,108)],
        PBS_specimen_IDs=[['sid'+str(i) for i in range(start, start+3)] for start in (5,8,11,14,17)],
        endpoint='difference of L4 condition medians of log2 loading-normalized signals',
        author_antibody_label='MAPK_pT202_Y204-R-V', matrix_row=TARGET,
        epitope='MAPK1 T185/Y187 and MAPK3 T202/Y204; mono-site recognition unresolved',
        forecast_sha256=forecast_sha256, scorer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        raw_persisted=False, total_ERK_ratio=False, **assessment)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('forecast', type=Path)
    parser.add_argument('--forecast-sha256', required=True)
    args = parser.parse_args()
    with args.forecast.open('rb') as handle:
        forecast_bytes = handle.read(65537)
    if len(forecast_bytes) > 65536:
        parser.error('Forecast exceeds 64 KiB')
    print(json.dumps(score_locked(forecast_bytes, args.forecast_sha256), indent=2, allow_nan=False))
