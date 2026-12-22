"""Relative promoter switching upstream of study 625's message and protein stocks."""
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.stats import rankdata


CHANNELS = ("ATAC_growth", "ATAC_low_EGF", "H3K4me3", "H3K27ac",
            "H3K4me1", "H3K27me3", "H3K9me3")
MODES = ("full", "no_chromatin", "no_stability", "no_both", "shuffle_chromatin",
         "shuffle_stability", "upstream", "constant_active", "instant", "unsaturated",
         "no_adaptation", "no_peers", "no_feedback", "unlimited", "decay_only")


@dataclass(frozen=True)
class Switch:
    f: np.ndarray
    g: np.ndarray
    tau: np.ndarray
    instant: bool = False

    def equilibrium(self, drive):
        """For fixed drive the ON fraction divided by basal f relaxes to D/(1-f+fD)."""
        total = 1. + self.f * (drive - 1.)
        return drive / total, total / self.tau

    def check(self, relative):
        if not (np.all(relative > 0) and np.all(relative * self.f <= 1.+1e-11)):
            raise ArithmeticError("Promoter active fraction outside its physical range")


def context(chrom, upstream=False):
    """Keep unknown evidence neutral, with an explicit one-ATAC-track exception."""
    if tuple(chrom["channels"]) != CHANNELS:
        raise ValueError("Unexpected chromatin channels")
    bp = chrom["upstream_bp" if upstream else "overlap_bp"]
    available = chrom["available"]
    mapped = available[:, 0]
    if (bp.shape != (len(mapped), len(CHANNELS)) or
            not np.array_equal(np.isfinite(bp), available) or np.any(np.isinf(bp)) or
            not np.all((0 <= bp[available]) & (bp[available] <= 2001)) or
            not np.all(available[:, 2:] == mapped[:, None]) or
            np.any(available[:, 1] & ~mapped)):
        raise ValueError("Invalid chromosome or peak coverage")
    strength = .5 * ((bp > 0) + bp / 2001.)
    atac = np.where(available[:, 1], strength[:, :2].mean(1), strength[:, 0])
    active = strength[:, 2:4].mean(1)
    repressive = strength[:, 5:].max(1)
    confidence = np.where(chrom["promoter_shared"], .5, 1.)
    g = .5 + confidence * np.where(mapped, (atac + active - 1.) / 4., 0.)
    tau = 5. * (1. + confidence * np.where(mapped, repressive, 0.))
    return g, tau


def shuffle_indices(meta, chrom, stability):
    """Reassign entire chromatin profiles among genes of similar evidence quality."""
    basal = meta["basal"][:, 0]
    positive = basal[np.isfinite(basal) & (basal > 0)]
    median = np.median(positive) if len(positive) else 0.
    abundance = np.select([~np.isfinite(basal), basal <= 0, basal < median], [0,1,2], 3)
    clocks = np.select([np.isfinite(stability["native_min"]),
                        np.isfinite(stability["rna_half_min"])], [0,1], 2)
    group = np.select([meta["modeled"], meta["pathway_reachable"] |
                       meta["gpr_reachable"]], [0,1], 2)
    buckets = defaultdict(list)
    for i, mask in enumerate(chrom["available"]):
        key = (tuple(mask), chrom["promoter_shared"][i], group[i], clocks[i], abundance[i])
        buckets[key].append(i)
    rng = np.random.default_rng(637)
    index = np.arange(len(basal))
    for key in sorted(buckets):
        index[buckets[key]] = rng.permutation(buckets[key])
    return index, len(buckets)


def configure(meta, chrom, stability, mode):
    """Build fresh parameter arrays for each run. Never overwrite the atlas clocks."""
    if mode not in MODES:
        raise ValueError("Unknown promoter variant")
    native = meta["rna_half_min"]
    keep = np.isfinite(native)
    if (not np.array_equal(native, stability["native_min"], equal_nan=True)
            or any(not np.array_equal(stability[k][keep], native[keep])
                   for k in ("rna_half_min", "rna_shuffle_min"))):
        raise ValueError("Native turnover has changed")
    rates = stability["rna_shuffle_min" if mode == "shuffle_stability" else "rna_half_min"]
    if mode in ("no_stability", "no_both"):
        rates = native
    if np.isinf(rates).any() or np.any(rates <= 0):
        raise ValueError("Invalid half-time")
    adjusted = dict(meta, rna_half_min=rates)
    idx = np.arange(len(native))
    if mode == "decay_only":
        return adjusted, "full", None, idx

    kind = mode if mode in ("no_adaptation","no_peers","no_feedback","unlimited") else "full"
    synthesis = meta["basal"][:, 0] * np.log(2.) / np.where(np.isnan(rates), 240., rates)
    valid = np.isfinite(synthesis) & (synthesis > 0)
    f = np.full(len(native), .25)
    if valid.any() and mode != "constant_active":
        f[valid] = .5 * (rankdata(synthesis[valid]) - .5) / valid.sum()
    if mode == "unsaturated":
        f.fill(0.)
    if mode in ("no_chromatin","no_both"):
        g, tau = np.full(len(f), .5), np.full(len(f), 5.)
    else:
        g, tau = context(chrom, mode == "upstream")
    if mode == "shuffle_chromatin":
        idx, _ = shuffle_indices(meta, chrom, stability)
    return adjusted, kind, Switch(f, g[idx], tau[idx], mode == "instant"), idx


def simulate(net, minutes, driver, switch, max_step=1.):
    """Extend the 625 exponential midpoint solver without changing its state updates."""
    times = np.asarray(minutes, float)
    driver = np.array(driver, float, copy=True)
    if (times.ndim != 1 or len(times) < 2 or times[0] != 0 or np.any(np.diff(times) <= 0)
            or not np.isfinite(times).all() or not 0 < max_step <= 1
            or driver.ndim != 2 or driver.shape[1] != 3 or len(driver) < 2 or driver[0,0] != 0
            or not np.isfinite(driver).all() or driver[-1,0] < times[-1]
            or np.any(np.diff(driver[:,0]) <= 0)):
        raise ValueError("Invalid signal or output times")

    def boundary(t):
        values = [np.interp(t, driver[:,0], signal) for signal in driver[:,1:].T]
        return np.repeat(np.tanh(.5 * np.asarray(values)), 2)

    rates = {}
    def advance(initial, mid, dt, end):
        a,h,p,m,b,v,u = mid
        if dt not in rates:
            rates[dt] = [-np.expm1(-dt*k) for k in (.2,1./60,net.processing,net.r,net.s)]
        ar,hr,pr,mr,vr = rates[dt]
        drive = .7 * (net.signal @ a)
        if net.mode != "no_feedback":
            drive += .12 * np.log2(v[net.index])
        activity = initial[0] + ar * (np.tanh(drive)-initial[0])
        activity[net.clamps] = boundary(end)
        target = np.exp2(net.drive(a,h))
        # A None switch reproduces the original initiation law bit for bit.
        updated = u
        if switch is not None:
            equilibrium, speed = switch.equilibrium(target)
            if switch.instant:
                updated = equilibrium
                current = equilibrium
            else:
                updated = initial[6] - np.expm1(-dt*speed)*(equilibrium-initial[6])
                current = u
            switch.check(updated)
            target = 1. + switch.g * (current-1.)
        binding = net.on * net.check(m,b)
        rate = binding + net.off
        engaged = initial[4] - np.expm1(-dt*rate)*(binding*m/rate-initial[4])
        return (activity, initial[1]+hr*(a-initial[1]), initial[2]+pr*(target-initial[2]),
                initial[3]+mr*(p-initial[3]), engaged, initial[5]+vr*(b/net.q-initial[5]),
                updated)

    a = np.zeros(len(net.nodes))
    a[net.clamps] = boundary(0.)
    one = np.ones(len(net.genes))
    state = a, np.zeros_like(a), one, one, net.q, one, one
    keys = ("activity","adaptation","precursor","rna","engaged","protein","free")
    output = {k: [] for k in keys}
    if switch is not None:
        output["promoter"] = []
    t = 0.
    for stop in np.union1d(times, driver[driver[:,0] <= times[-1], 0]):
        while t < stop:
            end = min(t+max_step, stop)
            mid = advance(state, state, (end-t)/2, (t+end)/2)
            state = advance(state, mid, end-t, end)
            t = end
        if stop in times:
            a,h,p,m,b,v,u = state
            free = net.check(m,b)
            levels = a,h,np.log2(p),np.log2(m),np.log2(b/net.q),np.log2(v),free
            for key, value in zip(keys, levels, strict=True):
                output[key].append(value)
            if switch is not None:
                if switch.instant:
                    u, _ = switch.equilibrium(np.exp2(net.drive(a,h)))
                switch.check(u)
                output["promoter"].append(np.log2(u))
    stacked = {k:np.stack(v) for k,v in output.items()}
    if not all(np.isfinite(v).all() for v in stacked.values()):
        raise ArithmeticError("Nonfinite trajectories")
    return stacked
