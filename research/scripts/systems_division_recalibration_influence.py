"""938. Pilot-only influence at fixed forward probabilities."""
import json
import numpy as np
from scipy.special import expit
from scripts import systems_division_recalibration as m
from scripts import systems_division_renewal as b

ISSUED = 'ff78f628c4287aa586a147bdfd0a5ab8720916f07003ffd4596c26406b5727da'


def explain(p,y,f):
    ratio = np.where(y,np.log(.25),np.log((1-.25*p)/(1-p)))
    units,idx,size = np.unique(f,return_inverse=True,return_counts=True)
    alert = p>=.1
    rate = np.bincount(idx,weights=ratio*alert)/size
    def gate(evidence):
        return .01+.98*expit(2*(evidence-np.log(8.)))
    details = []
    for j in range(len(units)):
        use = idx!=j
        selected = alert&~use
        expected = float(np.delete(rate,j).mean()*(len(f)-size[j]))
        details.append(dict(rows=int(size[j]),alerts=int(selected.sum()),events=int(y[selected].sum()),
                            expected=float(p[selected].sum()),contribution=float(rate[j]*len(p)/len(units)),
                            without_log_ratio=expected,without=gate(expected)))
    evidence = len(p)*rate.mean()
    np.testing.assert_allclose(sum(r['contribution'] for r in details),evidence,rtol=0.,atol=1.e-10)
    return dict(records=details,active=sum(r['alerts']>0 for r in details),gate=gate(evidence),
                log_ratio=evidence,equal_cell=gate(ratio[alert].sum()))


def run():
    release = json.loads(b.checked(m.HOME/'issued.json',ISSUED).read_text())
    panels = {}
    for site,entry in release['sites'].items():
        early = m.parent.parent.prev.previous('issued/'+site+'_forward.npz')
        n = entry['pilot']
        with np.load(early) as z:
            p = z['weight'][:n]*z['bank'][:n,[3,7]].mean(1)+(1-z['weight'][:n])*z['prior'][:n]
            note = explain(p,z['calibration']>=2,z['field'][:n])
        for key in ('log_ratio','gate'):
            np.testing.assert_allclose(note[key],entry[key],rtol=0.,atol=1.e-10)
        values = [r['without'] for r in note['records']]
        print(site,note['active'],note['gate'],note['equal_cell'],min(values),max(values))
        panels[site] = note
    report = dict(study=938,pilot_only=True,issued=ISSUED,panels=panels)
    print('Saved',m.parent.parent.save(m.HOME/'influence.json',report))


if __name__=='__main__':
    run()
