"""Use only earlier recipient outcomes to select a count forecast, or transport a peer rate change."""
import numpy as np

from hms_growth_adaptive import CAP,at,fold,forecasts,prefix

METHODS=("persistence","full_linear","recent_linear","recent_capped","damped12")


def select_curve(times,counts,targets):
    t,c=np.asarray(times,float),np.asarray(counts,float)
    last=t[-1]
    losses={m:[] for m in METHODS}
    for gap in (6,9,12):
        a,b=prefix(t,c,last-gap)
        if len(a)<3 or a[-1]-a[0]<6:
            continue
        middle=int(np.argmin(abs(t-(last+a[-1])/2)))
        indices=[middle,len(t)-1] if a[-1]<t[middle]<last else [len(t)-1]
        historic=forecasts(a,b,t[indices])
        for m in METHODS:
            losses[m].extend(np.abs(np.log2((np.array(historic[m])+.5)/(c[indices]+.5))))
    errors=np.array([np.mean(losses[m]) if losses[m] else 0. for m in METHODS])
    weight=np.exp(-(errors-min(errors))/.125)
    weight/=weight.sum()
    future=forecasts(t,c,targets)
    selected=np.exp(weight@np.log([np.array(future[m])+.5 for m in METHODS]))-.5
    return selected.tolist(),dict(zip(METHODS,map(float,weight)))


def recent_rate(curve,origin):
    previous=max(curve["hours"][0],origin-12.)
    start=at(curve,previous,True)
    final=at(curve,origin,True)
    if previous>=origin or start is None or final is None:
        return None
    return float(np.log((final+.5)/(start+.5))/(origin-previous))


def corrected_fold(donor,origin,target,recipient_rate):
    plain=fold(donor,origin,target)
    donor_rate=recent_rate(donor,origin)
    if plain is None or donor_rate is None or recipient_rate is None:
        return None
    tau=12./np.log(2)
    excess=np.clip(recipient_rate-donor_rate,-CAP,CAP)
    return float(plain*np.exp(excess*(-tau*np.expm1(-(target-origin)/tau))))
