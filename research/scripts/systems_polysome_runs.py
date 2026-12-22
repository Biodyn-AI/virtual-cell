"""Study 852. Post hoc sensitivity of the NCI results to author run identifiers."""
import csv
import gzip
import re
import sys

import numpy as np

from scripts import systems_polysome_crosscheck as audit
from scripts import systems_polysome_evaluation as evaluate
from scripts import systems_polysome_forecast as frozen
from scripts import systems_polysome_library as alignment
from scripts import systems_polysome_release as release
from scripts.systems_serum_reader import BASE, REPO, receipt, require

PLAN = 'dea958a9df29d3a273d408aae06f0641c15ed0803c9a5dbddfbcc68962f800c2'
PAIRS = 'af74912ec74f099e4dad802d59bc1bdd1503d760197177edbc0a61d676556cb9'
REGISTRATION = '2ba9f611ce46e12130b8ab26917de34ef50312370ea6779d8686e08536fd01d4'
ACQUISITION = '130476d5ca2787d18021ebbe95dfca59f168dcff39cf9d1e7e9f69556e71b845'
ROOT = BASE / '2026-12-19-systems-polysome-runs'
SPLITS = dict(pooled=slice(None), first=slice(0,2), second=slice(2,None))


def indices(labels, pairs):
    require(set(pairs) == set(labels) and len(labels) == len(pairs) == 23, 'NCI inventory')
    codes = {}
    for j,key in enumerate(labels):
        item = pairs[key]
        match = re.fullmatch(r'Run([12])_Sample_([TP])([02])([1-4])',item['author'])
        require(item['consistent'] is True and match is not None, 'Uncertain identity')
        run, fraction, arm, n = match.groups()
        slot = (int(arm)//2, int(fraction=='P'))
        members = codes.setdefault((int(run),int(n)),{})
        require(slot not in members,'Nonunique label')
        members[slot] = j
    common = [k for k in sorted(codes) if len(codes[k]) == 4]
    require(common == [(1,2),(1,3),(2,1),(2,3),(2,4)], 'Incomplete author groups')
    return np.array([[[codes[k][a,f] for k in common] for f in (0,1)] for a in (0,1)])


def original(counts):
    return counts[:,np.array([np.arange(i,i+5) for i in (0,12,6,18)]).reshape(2,2,5)]


def acquire():
    require(audit.sha(REPO/'docs/repeat_systems_polysome_runs_plan.md') == PLAN,'Plan mismatch')
    align = receipt(REPO/'results/systems_polysome_library_alignment.json',PAIRS)
    packet = alignment.COUNTS.parents[3]/'stress'
    note = receipt(packet/'issued.json',ACQUISITION)
    require(audit.sha(alignment.COUNTS) == note['sources']['NCI']['sha256']
            and note['lock'] == REGISTRATION, 'Changed source')
    frozen.verify('stress',packet.parents[1]/'lock.json',REGISTRATION)
    axis, data = audit.packet(packet/'private'/'NCI.npz',note['private']['NCI.npz'],('common','raw'))
    with gzip.open(alignment.COUNTS,'rt') as stream:
        reader = csv.reader(stream, delimiter='\t')
        labels = next(reader)[1:]
        keys, rows = zip(*[(r[0],r[1:]) for r in reader], strict=True)
    ref = release.roster.reference()
    mapping = release.secondary.resolve('NCI',keys,ref)
    matrix = np.array([rows[mapping[j]] for j in axis],dtype=float)
    np.testing.assert_array_equal(original(matrix), data)
    return axis, matrix[:,indices(labels,align['pairs'])]


def run(mode):
    axis, full = acquire()
    raw = full[:,:,:,SPLITS[mode]]
    dest = ROOT/mode
    dest.mkdir()
    reference = frozen.bank.load_reference()
    chrom, atlas, _ = reference
    groups = audit.folds(chrom[axis])
    inputs = release.visible(raw)
    estimates = frozen.predict(axis,inputs,.1,reference,frozen.fit(.1,chrom,atlas))
    path = dest/'estimates.npy'
    np.save(path,estimates,allow_pickle=False)
    np.testing.assert_array_equal(np.load(path,allow_pickle=False),estimates)
    target, ref = evaluate.outcomes(raw, groups, .1)
    report = evaluate.assess(frozen.LABELS, estimates, target, ref, chrom[axis])
    verified = audit.verify_panel(report,frozen.LABELS,estimates,raw,chrom[axis],.1)
    transfer = alignment.correlations(estimates[:,:,1].T,target.T,chrom[axis])
    output = dict(mode=mode, plan=PLAN, alignment=PAIRS, lock=REGISTRATION, acquisition=ACQUISITION,
                  labels=frozen.LABELS, forecasts=audit.sha(path), correlation=transfer,
                  assessment=report, verified=True, favored=verified)
    return release.save(dest/'scores.json',output)


if __name__ == '__main__':
    print(run(sys.argv[1]), flush=True)
