"""Forecast the old protein fraction at 24 h from two earlier isotope measurements."""
import argparse
import csv
from pathlib import Path

import numpy as np


def kinetic(early, latest, hour, weight, fallback, first_hour=4):
    """Project a positive old-label fraction, optionally blending two measured loss rates."""
    if not 0 < first_hour < hour < 24 or not 0 <= weight <= 1:
        raise ValueError('Expected 0 < first hour < latest hour < 24 and a recent weight between 0 and 1.')
    safe = np.maximum(latest,1e-12)
    full_rate = -np.log(safe)/hour
    recent_rate = np.maximum(0,np.log(np.maximum(early,1e-12)/safe)/(hour-first_hour))
    predicted = latest*np.exp(-(24-hour)*((1-weight)*full_rate+weight*recent_rate))
    # With one landmark the only estimable rate starts at the pulse. With
    # neither, the caller can supply a historical forecast or leave it missing.
    return np.where(np.isfinite(predicted),predicted,np.where(np.isfinite(latest),latest**(24/hour),
                    np.where(np.isfinite(early),early**(24/first_hour),fallback)))


def predict_csv(source, destination, first_hour, latest_hour, recent_weight):
    if source.resolve()==destination.resolve():raise ValueError('Use a separate output file')
    with source.open(newline='') as stream:
        reader=csv.DictReader(stream)
        if not {'gene','early_old_fraction','latest_old_fraction'}<=set(reader.fieldnames or []):
            raise ValueError('Input requires gene, early_old_fraction and latest_old_fraction columns')
        rows=list(reader)
    def fractions(name):
        values=np.array([float(row[name]) if row.get(name,'').strip() else np.nan for row in rows])
        if np.any((values<0)|(values>1)):raise ValueError(f'{name} outside [0,1]')
        return values
    estimates=kinetic(fractions('early_old_fraction'),fractions('latest_old_fraction'),latest_hour,
                      recent_weight,fractions('historical_old_fraction_24h'),first_hour=first_hour)
    with destination.open('w',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['gene','predicted_old_fraction_24h'])
        for row,value in zip(rows,estimates,strict=True):writer.writerow([row['gene'],float(value) if np.isfinite(value) else ''])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--first-hour',type=float,default=4);p.add_argument('--latest-hour',type=float,default=12)
    p.add_argument('--recent-weight',type=float,default=1,help='Fraction of the recent rate in the projected rate')
    a=p.parse_args();predict_csv(a.input,a.output,a.first_hour,a.latest_hour,a.recent_weight)
