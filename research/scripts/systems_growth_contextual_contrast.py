"""933. Inspect signed paired differences after scoring, with no new outcomes or models."""
import json
from pathlib import Path
import numpy as np
from scripts.systems_growth_surface_contrast import contrast, selected, checked

OUT = Path('/Volumes/EXTERNAL_USB/Code/virtual-human-cell/analyses/2026-12-19-systems-growth-contextual')
PIN = '52cb8273d74e26c8d3f2bf1c6337f0b16c32eec224531a77bd0294bde3470b23'


def paired(z,groups):
    return dict(expose=contrast(z,'visible933','hidden933'),
                attention=contrast(z,'visible933','pool933'),
                thinning=contrast(z,'visible933','dense933'),selected=selected(z,groups))


def run():
    report = json.loads(checked(OUT/'scores/summary.json',PIN).read_text())
    assert __debug__ and report['study']==933
    panels = {}
    for file,pin in report['files'].items():
        key = file[:-4]
        with np.load(checked(OUT/'scores'/file,pin)) as z:
            panels[key] = paired(dict(z),report['panels'][key]['groups'])
    with (OUT/'contrasts.json').open('x') as out:
        json.dump(dict(post_hoc=True,study=933,scores=PIN,panels=panels),out,indent=2,allow_nan=False)
        out.write('\n')


if __name__=='__main__':
    run()
