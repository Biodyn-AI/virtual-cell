"""Apply the fixed pilot agreement rule to two non-neural WTC11 RNA panels."""
import argparse
import json
from pathlib import Path

import numpy as np

from neural_pilot_confidence import score_panel
from neural_transfer_v2_h9 import column_index
from neural_transfer_v2_modes import predict


def evaluate(archive, parameters):
    source = archive/'neural-transfer-v2/h9-forecasts.npz'
    panels = archive/'2026-11-30-wtc-recurrence/derived/panel.npz'
    fitted = json.loads(parameters.read_text())
    output = {}
    with np.load(source) as bank, np.load(panels) as study:
        genes = bank['genes'].tolist()
        targets = study['targets'].tolist()
        cols = column_index(study['genes'], genes)
        for state in ('cm', 'stem'):
            profiles = study[state][:, :, cols]
            forecast = predict(profiles[:2], genes, bank['variability'], fitted)
            output[state] = score_panel(targets, profiles[:2], profiles[2:], forecast)
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('archive', 'parameters', 'output'):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(evaluate(args.archive, args.parameters), indent=2, allow_nan=False)+'\n')
