"""Issue all study 594 states and verify inputs without a receiving expression table."""
import argparse
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np

from vhcell.systems_cell import Circuit, CLOCKS, INPUTS, MODES, kinase_input, simulate
from vhcell.systems_regulation import load_evidence

REPO = Path(__file__).resolve().parents[1]
SOURCES = {
    "collectri.tsv": "e792a2ba10765f7fcd0c518c6200c1d91ad73676dadb07252247a7d9dd0e384c",
    "signaling.tsv": "c7e7d6f9aecdc3e96e30ba379699600417ec41fd537a870b3019072b3b829066",
    "hgnc_complete_set.txt": "40c6b8be5076a51627fad2ce94a7d3b454d02eeae29a235548b1d73834bca4ea",
    "wellcomeopenres-3-15665-s0005.tgz": "46295b02efc65eef37a53064ea870d6cbb156fede90a3b20d87b5b9c1dfeac76",
    "wellcomeopenres-3-15665-s0006.tgz": "2460a68ceac8b96605c6a6adb008d95e95aa2342d9aa00421b684673d0b4cf85",
    "ENCFF266LDC.tsv": "1b979e1c1712c768be61e88dc9debf4f54139c033ba46a5e3fed407acf562344",
    "ENCFF817WBI.tsv": "91e7d8c986ec523aaf415edb70b122d088bb8019807eaed7df543732537501df",
    "ENCFF742EGR.tsv": "fd85d5085b669f1901113ffbfdc26aae5001ff048f79ed8b61e2ba57a97fb791",
    "ENCFF730CFV.tsv": "a3e54aa3ec531af763b13f2412bd9c55d0f9360285c4a4ec434d2332b2d24841"
}
NATIVE = {
    "class_i_erk_transmission_tight.json.gz": "deb979793783dc12ae4ce3eeca0ad67b26e2c15c72b45d8be8e8aaa5b1458b77",
    "class_i_erk_transmission_standard.json.gz": "ac17565df982dca6bd350e94ccd4c660fb8bc08403d4f31aa0eedecbd45a52be",
    "human_mature_rna_chase_fit.json.gz": "6b5096438bcf78523ec488ac1954c9028919a8afcf4206aca9f3202fa7c194df",
    "egf_plc_ip3_native_forecast.json.gz": "d9cb87646ce3ab080a8c3d12adde3c83495605a7a1a8bdaf07224f120e3cb19a"
}
FILES = ('docs/systems_cell_plan.md','src/vhcell/systems_regulation.py','src/vhcell/systems_cell.py',
         'scripts/systems_cell_issue.py','tests/test_systems_cell.py','tests/test_systems_regulation.py')


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_native(folder, responses):
    for directory, expected in ((folder, SOURCES), (responses, NATIVE)):
        for name, pin in expected.items():
            if digest(directory/name) != pin:
                raise ValueError(f'Input checksum mismatch for {name}')
    def load(stem):
        with gzip.open(responses/(stem+'.json.gz')) as stream:
            return json.load(stream)
    late = load('egf_plc_ip3_native_forecast')
    return {key:kinase_input(load('class_i_erk_transmission_'+key),late)
            for key in ('standard','tight')}


def issue(folder):
    start = time.monotonic()
    drivers = read_native(folder/'sources', REPO/'results')
    code = {name:digest(REPO/name) for name in FILES}
    if code[FILES[0]] != 'cd27cd7d408f98156329281697800c047165398c455dc41d5264f72f1034e4df':
        raise ValueError('Different protocol')
    ev = load_evidence(folder/'sources', REPO/'results/human_mature_rna_chase_fit.json.gz')
    net = Circuit(ev)
    targets = set(net.genes)
    counts = dict(coding=len(ev.catalog), signaling=len(ev.signaling), transcription=len(ev.transcription),
                  genes=len(net.genes), nodes=len(net.nodes), clamped=len(INPUTS),
                  turnover_rna=len(targets.intersection(ev.rna_minutes)), spans=len(targets.intersection(ev.spans)),
                  turnover_protein=len(targets.intersection(ev.protein_minutes)), mass=int((net.mass>0).sum()))
    counts['states'] = counts['nodes']-counts['clamped']+3*counts['genes']
    print('Topology', counts, flush=True)
    out = folder/'issued'
    out.mkdir()
    with (out/'kinetics.csv').open('x') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['gene','chromosome','delay_min','rna_half_min','protein_half_min',
                         'mass_fraction','span_known','rna_measured','protein_measured'])
        for i,g in enumerate(net.genes):
            writer.writerow([g, ev.catalog[g][1], net.delay[i], net.rna_half[i], net.protein_half[i],
                             net.mass[i], g in ev.spans, g in ev.rna_minutes, g in ev.protein_minutes])
    with (out/'drivers.json').open('x') as f:
        json.dump({name:v.tolist() for name,v in drivers.items()},f)
    summaries, hashes = {}, {}
    for mode in (*MODES, 'half_step'):
        forecast = simulate(net,CLOCKS,drivers['standard' if mode=='standard' else 'tight'],
                            mode='full' if mode=='half_step' else mode, max_step=.5 if mode=='half_step' else 1.)
        path = out/(mode+'.npz')
        with path.open('xb') as f:
            np.savez(f, genes=net.genes, nodes=net.nodes, minutes=CLOCKS, **forecast)
        hashes[path.name] = digest(path)
        with np.load(path) as saved:
            for k,values in forecast.items():
                np.testing.assert_array_equal(saved[k],values)
        if mode == 'full':
            reference = forecast
        if mode == 'zero':
            assert all((v == (1 if k=='allocation' else 0)).all() for k,v in forecast.items())
        response = {k:int((abs(v).max(axis=0)>.001).sum()) for k,v in forecast.items() if k!='allocation'}
        summaries[mode] = dict(changed=response, allocation_min=float(forecast['allocation'].min()),
                               max_delta={k:float(abs(v-reference[k]).max()) for k,v in forecast.items()})
        print(mode, round(time.monotonic()-start,1), response, flush=True)
    for name in ('kinetics.csv','drivers.json'):
        hashes[name] = digest(out/name)
    assert all(digest(REPO/name)==pin for name,pin in code.items())
    report = dict(code=code, sources=SOURCES, native=NATIVE, counts=counts, minutes=CLOCKS,
                  modes=summaries, files=hashes)
    with (out/'issued.json').open('x') as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print('Issued',digest(out/'issued.json'),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    issue(parser.parse_args().folder)
