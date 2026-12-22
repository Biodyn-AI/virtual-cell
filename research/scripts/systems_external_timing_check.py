"""Verify 736 forecast construction and separately test held-source timing."""
import json
from pathlib import Path
import sys
import numpy as np

from scripts import systems_external_timing as ext


def integral(m, fractions, location, sd):
    """Integrate the convolution kernel by Gauss-Legendre, independently of the recurrence."""
    grid = np.array([0., 180., 360., 720., 1440.])
    nodes, weights = np.polynomial.legendre.leggauss(24)
    curve = np.exp2(np.column_stack((np.zeros(len(m)), np.clip(m[:, None]*fractions, -6., 6.), m)))
    total = np.zeros(len(m))
    for j in [-1, 0, 1]:
        k = np.log(2.) / np.exp2(location + j*np.sqrt(3.)*sd)
        contribution = np.exp(-1440.*k)
        for t, (a, b) in enumerate(zip(grid[:-1], grid[1:], strict=True)):
            width = (b-a)*.5
            minutes = .5*(a+b)+width*nodes
            kernel = np.exp(np.outer(k, minutes-1440.)) * weights
            start = kernel @ (.5*(1.-nodes))
            stop = kernel @ (.5*(1.+nodes))
            contribution += k*width*(start*curve[:, t]+stop*curve[:, t+1])
        total += (2./3. if j == 0 else 1./6.)*contribution
    return np.log2(total)


def scalar(donors, rna, groups):
    """Reconstruct the nominee directly from source replicates and the receiver endpoint."""
    a, b = [v.mean(1) for v in donors]
    d = a[:, 3]*b[:, 3]
    vector = np.column_stack([.5*(a[:, j]*b[:, 3]+b[:, j]*a[:, 3]) for j in range(3)])
    centered = rna - np.nanmedian(rna)
    z = np.clip(centered/max(.05, np.nanmedian(abs(centered))/.67449), -6., 6.)
    endpoint = (a[:, 3]+b[:, 3])*.5
    ok = np.isfinite(endpoint)&np.isfinite(z)
    norm = np.sqrt(np.sum(z[ok]**2)*np.sum(endpoint[ok]**2))
    multiplier = np.sqrt(np.clip(np.sum(z[ok]*endpoint[ok])/norm, 0., 1.)) if norm else 0.
    total = np.nansum(d)
    overall = np.nansum(vector, axis=0)/total if total>0 else np.array([1/8, 1/4, 1/2])
    overall = np.clip(overall, -.5, 1.5)
    curves = {}
    for g in np.unique(groups):
        mass = np.nansum(d[groups==g])
        numerator = np.nansum(vector[groups==g],axis=0)
        curves[g] = (np.clip((numerator+256.*overall)/(mass+256.), -.5, 1.5) if mass>0 else overall)
    y = np.empty_like(vector)
    for i, g in enumerate(groups):
        y[i] = curves[g]
        if d[i]>0 and z[i]*a[i, 3]>0:
            w = multiplier*d[i]/(2.+d[i])
            y[i] = curves[g]*(1.-w)+w*np.clip(vector[i]/d[i], -.5, 1.5)
    return y


def inference(labels, chrom, errors, draws=16384):
    groups, key, freq = np.unique(chrom, return_inverse=True, return_counts=True)
    total = np.column_stack([np.bincount(key, weights=v) for v in errors])
    n = len(groups)
    sample = np.random.default_rng(736).integers(n, size=(draws, n))
    mult = np.column_stack([(sample==j).sum(1) for j in range(n)])
    weights = np.vstack((np.ones(n), 1.-np.eye(n), mult))
    loss = (weights @ total)/(weights @ freq)[:, None]
    base = loss[:, 0]
    output = dict(chromosome=groups.tolist(), genes=len(chrom), loss=float(base[0]))
    alt = dict(zip(labels[1:], loss[:, 1:].T, strict=True))
    alt["best"] = loss[:, 1:].min(1)
    for name, competitor in alt.items():
        gain = competitor-base
        output[name] = dict(loss=float(competitor[0]), gain=float(gain[0]),
                            omissions=gain[1:n+1].tolist(),
                            interval_95=np.quantile(gain[-draws:], [.025,.975]).tolist(),
                            interval_97_5=np.quantile(gain[-draws:], [.0125,.9875]).tolist())
    output["winner"] = labels[1+int(np.argmin(loss[0, 1:]))]
    return output


def frozen(root, pin):
    packet = root / "issued/issued.json"
    if ext.digest(packet)!=pin:
        raise ValueError("Unregistered predictions")
    registered = json.loads(packet.read_bytes())
    if (registered["study"] != 736 or registered["plan"] != ext.PLAN or
            registered["methods"] != ext.NAMES or registered["nominee"] != "external_context"):
        raise ValueError("Different plan or release")
    return registered


def verify_site(root, site, pin):
    out = root / "issued"
    files = ext.paths(root, site)
    target = out / (site+".npz")
    history = out / (site+"_history.npz")
    receipt = out / (site+".json")
    destination = root / ("check_"+site+".json")
    sys.addaudithook(ext.guard([*files.values(), out/"issued.json", receipt, target, history, destination]))
    registered = frozen(root, pin)
    if (ext.digest(receipt) != registered["sites"][site]
            or any(ext.digest(f) != registered["files"][f.name] for f in (target, history))):
        raise ValueError("Changed forecast")
    note = json.loads(receipt.read_bytes())
    inputs, code = ext.authenticate(files, site)
    assert note["inputs"] == inputs and code == registered["code"]
    genes, covariates, raw, _, counts = ext.sources(files)
    assert counts == note["counts"]
    with np.load(files["rna"]) as assay, np.load(files["clocks"]) as clocks:
        rna, valid = assay["rna"], assay["valid"]
        loc, sd = clocks["location"], clocks["sd"]
        np.testing.assert_equal(assay["genes"], genes)
        np.testing.assert_equal(assay["chromosome"], covariates[0])
    with np.load(target) as f, np.load(history) as h:
        for packet in (f,h):
            np.testing.assert_equal(packet["genes"], genes)
        np.testing.assert_equal(f["valid"], valid)
        np.testing.assert_equal(f["names"], ext.NAMES)
        np.testing.assert_equal(f["minutes"], [1440])
        np.testing.assert_equal(h["minutes"], ext.CLOCK)
        y = f["protein"]
        fractions = dict(zip(h["names"],h["fractions"],strict=True))
        m = h["endpoint"]
    assert np.isfinite(y).all() and not y[:, ~valid].any()
    np.testing.assert_equal(y[-1], np.nan_to_num(rna))
    np.testing.assert_equal(y[-4], m)
    np.testing.assert_equal(fractions["consensus"], .5*(fractions["context"]+fractions["regression_mean"]))
    np.testing.assert_equal(fractions["regression_mean"], .5*(fractions["ridge"]+fractions["trees"]))
    rebuilt = scalar([ext.standard(x) for x in raw], rna, covariates[1])
    fraction_gap = float(abs(rebuilt-fractions["context"]).max())
    factor = .5+.5*np.sqrt(note["readout"]["quality"])
    gaps = {}
    for i, k in enumerate(ext.METHODS):
        if k in ["raw","direct"]:
            continue
        if i%4==0:
            ext.resources()
        endpoint = np.nan_to_num(np.clip(rna-np.nanmedian(rna),-5.,5.)) if k=="unshrunk" else m
        mean, sigma = (np.full_like(loc,np.log2(1440.)),np.zeros_like(sd)) if k=="constant" else (loc,sd)
        value = integral(endpoint, fractions.get(k,rebuilt), mean, sigma)
        expected = np.where(valid,factor*(value-np.median(value[valid])),0.)
        gaps[k] = float(np.max(np.abs(y[i]-expected)))
    assert max(gaps.values())<1.e-10 and fraction_gap<1.e-12
    ext.record(destination, dict(site=site, issuance=pin, gaps=gaps, timing=fraction_gap,
                                 eligible=int(valid.sum()), max_gap=max(gaps.values())))


DONORS = ("Hartmann","Freiburg")


def issue_donor(root, pin):
    """Freeze both prediction directions before evaluating held early trajectories."""
    files = ext.paths(root, None)
    paths = [root/(site+".npz") for site in DONORS]
    receipt = root/"donor_issued.json"
    sys.addaudithook(ext.guard([*files.values(), root/"issued/issued.json", *paths, receipt]))
    frozen(root, pin)
    inputs, code = ext.authenticate(files, None)
    genes, covariates, raw, _, counts = ext.sources(files)
    records = {}
    for j, site in enumerate(DONORS):
        # The held source is only queried at 24 h. At each rotation its omitted
        # replicate contributes neither features nor normalization of those inputs.
        donor = [ext.standard(raw[1-j])]
        fitted = ext.learners(donor, covariates[2])
        estimates, details = [], []
        for r in range(raw[j].shape[1]):
            x = np.delete(raw[j][:, :, 3], r, axis=1).mean(1)
            endpoint = x-np.nanmedian(x)
            profiles, notes = ext.fractions(donor, endpoint, covariates, fitted)
            labels = [*profiles,"zero"]
            pred = [endpoint[:, None]*fraction for fraction in profiles.values()]
            pred.append(np.where(np.isfinite(pred[0]), 0., np.nan))
            estimates.append(np.stack(pred))
            details.append(notes)
        known = np.isfinite(donor[0]).all((1,2))
        digest = ext.save(paths[j], genes=genes, chromosome=covariates[0], minutes=np.array(ext.CLOCK[:3]),
                          names=np.array(labels), predictions=np.stack(estimates), known=known)
        records[site] = dict(prediction=digest, timing=details)
    ext.record(receipt,dict(study=736, primary=pin, code=code, inputs=inputs, coverage=counts,
                            verifier=ext.digest(Path(__file__)), records=records))


def donor_check(root, pin):
    """Only these external RNA rows are scored. No 712 packets are accessible."""
    files = ext.paths(root, None)
    receipt = root/"donor_issued.json"
    answer = root/"donor_check.json"
    paths = [root/(site+".npz") for site in DONORS]
    sys.addaudithook(ext.guard([*files.values(), receipt, answer, *paths]))
    if ext.digest(receipt) != pin:
        raise ValueError("Invalid source forecast release")
    manifest = json.loads(receipt.read_bytes())
    inputs, code = ext.authenticate(files, None)
    assert inputs == manifest["inputs"] and code == manifest["code"]
    assert ext.digest(Path(__file__)) == manifest["verifier"]
    genes, covariates, raw, _, _ = ext.sources(files)
    reports = {}
    for j, site in enumerate(DONORS):
        ext.resources()
        if ext.digest(paths[j]) != manifest["records"][site]["prediction"]:
            raise ValueError("Donor holdout changed")
        with np.load(paths[j]) as f:
            names = f["names"].tolist()
            predicted = f["predictions"]
            support = f["known"]
            np.testing.assert_equal(genes, f["genes"])
            np.testing.assert_equal(covariates[0], f["chromosome"])
            np.testing.assert_equal(ext.CLOCK[:3], f["minutes"])
        assert names[0] == "context" and len(set(names)) == len(names)
        observed = np.stack([ext.endpoint_and_truth(raw[j], r)[1] for r in range(len(predicted))])
        valid = np.isfinite(observed).all(axis=(0, 2))
        np.testing.assert_equal(support, np.isfinite(raw[1-j]).all((1,2)))
        assert np.isfinite(predicted[:, :, valid]).all() and np.isnan(predicted[:, :, ~valid]).all()
        mae = np.abs(predicted-observed[:, None, :, :]).mean(0)
        reports[site] = {}
        for label, mask in (("all",valid), ("shared",valid&support), ("unsupported",valid&~support)):
            if np.sum(mask)<2:
                reports[site][label] = dict(genes=int(mask.sum()))
                continue
            losses = mae[:, mask]
            item = inference(names,covariates[0][mask],losses.mean(-1))
            item["by_minute"] = {name: x.tolist() for name, x in zip(names,losses.mean(1),strict=True)}
            reports[site][label] = item
    ext.record(answer,dict(study=736, donor_issue=pin, minutes=list(ext.CLOCK[:3]),
                          draws=16384, seed=736, sites=reports))


if __name__=="__main__":
    assert __debug__
    root, action, pin = Path(sys.argv[1]).resolve(), sys.argv[2], sys.argv[3]
    if action in ext.SITE:
        verify_site(root, action, pin)
    elif action == "issue":
        issue_donor(root, pin)
    elif action == "check":
        donor_check(root, pin)
    else:
        raise ValueError("Unknown verification action")
