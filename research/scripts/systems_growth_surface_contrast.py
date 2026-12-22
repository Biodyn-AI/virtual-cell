"""Secondary 891 interpretation. Uses no new forecast or target, only signed archived arrays."""
import hashlib
import json
from pathlib import Path
import numpy as np
from scripts.systems_growth_context_contrast import contrast

OUT = Path('/Volumes/EXTERNAL_USB/Code/virtual-human-cell/analyses/2026-12-19-systems-growth-surface')


def size(full,pair):
    direct = np.abs(full[:,0]-pair[:,0])
    triple = np.abs(full[:,5])
    return dict(triple_median=np.median(triple),triple_mean=triple.mean(),
                difference_median=np.median(direct),difference_mean=direct.mean())


def contrasts(z):
    return dict(triple_direct=contrast(z,'direct891','direct_pair891'),
                triple_tree=contrast(z,'tree891','tree_pair891'),
                pair_calibration=contrast(z,'pair891','empty891'),
                pair_tree=contrast(z,'tree_pair891','tree_empty891'))


def selected(z,groups):
    # The archived fixed-comparison keys are aliases for each point winner.
    labels = z["names"].tolist()
    gain = contrast(dict(z,names=np.array(["expanded_winner","previous_winner"]),
                         mae=np.array([z["mae"][labels.index(groups[k]["winner"])]
                                       for k in ("expanded_winner","previous_winner")])),
                    "expanded_winner","previous_winner")
    return dict(gain,previous=groups["previous_winner"]["winner"],expanded=groups["expanded_winner"]["winner"])



def checked(path,pin):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=pin:
        raise ValueError('Digest mismatch')
    return path


def main():
    report = json.loads((OUT/'verification.json').read_text())
    scores = json.loads(checked(OUT/'scores/summary.json',report['scores']).read_text())
    issuing = json.loads(checked(OUT/'issued/issued.json',report['issued']).read_text())
    assert __debug__ and scores['issued']==report['issued'] and scores['study']==891
    panels,terms = {},{}
    for file,pin in scores['files'].items():
        with np.load(checked(OUT/'scores'/file,pin)) as f:
            panels[file[:-4]] = contrasts(f)
            panels[file[:-4]]["selected"] = selected(f,scores["panels"][file[:-4]]["groups"])
    for file,pin in issuing['files'].items():
        if '_' in file:
            with np.load(checked(OUT/'issued'/file,pin)) as f:
                terms[file[:-4]] = size(f['full'],f['pair'])
    assert len(terms)==4 and len(panels)==8
    with (OUT/'contrasts.json').open('x') as out:
        json.dump(dict(post_hoc=True,study=891,scores=report['scores'],sizes=terms,panels=panels),
                  out,indent=2,allow_nan=False)
        out.write('\n')


if __name__=='__main__':
    main()
