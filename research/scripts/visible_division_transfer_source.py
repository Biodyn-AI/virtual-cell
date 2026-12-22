"""Read on-support Cornwell daughters with prefix-only Min predictor inputs."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from daughter_reporter_source import ARMS, SHEETS, SOURCE_SHA, TRAIN_HOURS, paired_cells, window_pair
from lineage_clock import save
from rb_independent_division import digest

TEST = (2.4, 8.4, 14.4)


def decision(arm, ident, birth, division, exit_time, cdk, apc, hour):
    age = round(hour - birth, 1)
    if not -12 <= birth <= 0 or not 6 <= age <= 30:
        return None
    if (division is not None and division <= hour) or (exit_time is not None and exit_time <= hour):
        return None
    now = int(round((hour + 12) * 5))
    first = int(round((birth + 12) * 5))
    visible = np.isfinite(cdk) & (cdk > 0)
    if not visible[now]:
        return None
    # An annotated birth establishes presence at that frame even when the
    # reporter is missing during the mitosis itself. Any subsequent zero
    # breaks the known daughter segment. No pre-birth reading is available.
    prefix = cdk[first : now + 1]
    local = now - first
    missing = np.flatnonzero(~visible[first + 1 : now + 1])
    segment = age if not len(missing) else (local - 2 - missing[-1]) / 5
    current, previous = window_pair(prefix, prefix, local)
    phase, prior_phase = window_pair(apc[first : now + 1], prefix, local)
    lagged, prior_lagged = window_pair(apc[first : now + 1], prefix, local - 6)
    hit = division is not None and division <= hour + 6
    after = division is not None and division > hour + 6
    return dict(
        id=ident,
        arm=arm,
        field=f"{arm}@{hour}",
        active=arm != "DMSO",
        age=age,
        hour=hour,
        segment=float(segment),
        cdk2=current,
        prior_cdk2=previous,
        apc=phase,
        prior_apc=prior_phase,
        lag_apc=lagged,
        lag_prior_apc=prior_lagged,
        y=bool(hit),
        resolved=bool(hit or after or visible[now + 30 :].any()),
        exact=bool(hit or after or visible[now + 30]),
    )


def prepare(path):
    from openpyxl import load_workbook

    if digest(path) != SOURCE_SHA:
        raise ValueError("Unexpected Cornwell ED3a workbook")
    wb = load_workbook(path, read_only=True, data_only=True)
    groups, total = {}, {}
    try:
        for arm, sheet in zip(ARMS, SHEETS):
            rows = []
            count = 0
            for ident, birth, division, exit_time, cdk, apc in paired_cells(wb, sheet):
                count += 1
                if division is not None and division <= birth:
                    raise ValueError("Non-increasing mitosis events")
                for hour in sorted(TRAIN_HOURS + TEST):
                    row = decision(arm, ident, birth, division, exit_time, cdk, apc, hour)
                    if row is not None:
                        rows.append(row)
            groups[arm], total[arm] = rows, count
    finally:
        wb.close()
    return dict(groups=groups, source_ids=total, raw_sha256=SOURCE_SHA)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("workbook", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    save(args.output, prepare(args.workbook))
