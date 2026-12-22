"""Predict a later isotope distribution from a time series ending at the forecast origin."""
import numpy as np


def distribution(values):
    z=np.asarray(values,float)
    ordered=np.sort(z)[::-1]
    threshold=(np.cumsum(ordered)-1)/np.arange(1,len(z)+1)
    count=int((ordered>threshold).sum())
    return np.maximum(z-threshold[count-1],0)


def transit(times, tau1, tau2):
    """Probabilities of occupying the three successive states of a two-rate process."""
    t=np.asarray(times,float)
    p0=np.exp(-t/tau1)
    if np.isclose(tau1,tau2):
        p1=(t/tau1)*p0
    else:
        p1=tau2*(p0-np.exp(-t/tau2))/(tau1-tau2)
    return np.column_stack((p0,p1,1-p0-p1))


def stage_fit(times, y, future, pair, penalty, constrained):
    basis=transit(np.r_[times,future],*pair)
    a=basis[:-1,1:]
    start=y[0]
    target=y-basis[:-1,:1]*start
    gram=a.T@a+np.eye(2)*penalty
    b=a.T@target+penalty*np.vstack((y[-1],y[-1]))
    pars=np.linalg.solve(gram,b)
    if constrained:
        # Exact two-block quadratic using coordinate updates and Euclidean
        # projections; each latent isotope distribution carries one unit of mass.
        pars=np.array([distribution(q) for q in pars])
        for _ in range(18):
            pars[0]=distribution((b[0]-gram[0,1]*pars[1])/gram[0,0])
            pars[1]=distribution((b[1]-gram[1,0]*pars[0])/gram[1,1])
    return distribution(basis[-1,0]*start + basis[-1,1:]@pars)


def base_curves(times, y, future):
    t=times/times[-1]; h=future/times[-1]
    last=y[-1]
    yield "persistence","fixed",last
    for fraction in (.25, .6, 1):
        for log in (False,True):
            clock=np.log1p(t*8) if log else t
            end=np.log1p(h*8) if log else h
            use=slice(-min(3,len(t)),None)
            xx=clock[use]-clock[use].mean()
            slope=xx@y[use]/max(xx@xx,1e-12)
            yield "log_trend" if log else "linear_trend",str(fraction),distribution(last+fraction*slope*(end-clock[-1]))
    for damp in (.25,1,4):
        width=t[-1]-t[-2]
        step=(1-np.exp(-(h-1)/damp))*damp/max(width,1e-12)
        yield "damped_slope",str(damp),distribution(last+step*(last-y[-2]))
    for tau in (.03,.12,.4,1.5,6):
        w=1-np.exp(-t/tau)
        dest=(w@(y-(1-w[:,None])*y[0])+.02*last)/(w@w+.02)
        end=1-np.exp(-h/tau)
        yield "one_stage",str(tau),distribution((1-end)*y[0]+end*distribution(dest))
    for fast,slow in ((.035,.25),(.08,.5),(.12,1),(.2,2),(.35,3.5),(.05,2),(.4,.4)):
        for pen in (.015,.18):
            for constrained in (False,True):
                key=f"{fast},{slow},{pen}"
                yield ("transit" if constrained else "unconstrained_modes"),key,stage_fit(t,y,h,(fast,slow),pen,constrained)


def extrapolators(times, y, future):
    times=np.asarray(times,float);y=np.asarray(y,float)
    if len(times)!=len(y) or len(times)<3 or not (np.diff(times)>0).all() or future<=times[-1]:
        raise ValueError("An ordered pre-issue series and a later evaluation time are required")
    if times[0]>0:
        zero=np.zeros(y.shape[1]);zero[0]=1
        times=np.r_[0,times];y=np.vstack((zero,y))
    if not np.isfinite(y).all() or y.min() < -1e-10 or not np.allclose(y.sum(1),1,atol=1e-8):
        raise ValueError("Each observation must be a complete probability distribution")
    final={(k,s):v for k,s,v in base_curves(times,y,future)}
    # All settings and blend weights come from rolling predictions of already
    # measured values. The last three observed horizons emphasize recent dynamics.
    hold=np.arange(max(2,len(times)-3),len(times))
    history={k:[] for k in final}
    for j in hold:
        for k,s,v in base_curves(times[:j],y[:j],times[j]):
            history[k,s].append(v)
    risks={k:float(np.mean(abs(np.array(v)-y[hold]))) for k,v in history.items()}
    keys=sorted({k for k,_ in final})
    selected={k:min(((r,s) for (m,s),r in risks.items() if m==k))[1] for k in keys}
    estimates={k:final[k,s] for k,s in selected.items()}
    for kind in ("conventional_stack","two_stage"):
        methods=[k for k in keys if k!="transit"] if kind=="conventional_stack" else ["persistence","transit"]
        loss=np.array([risks[k,selected[k]] for k in methods])
        # Using a fraction of recent carry error fixes the weight scale across metabolites.
        temperature=max(.004,.25*risks["persistence","fixed"])
        weights=np.exp(-(loss-loss.min())/temperature)
        estimates[kind]=np.average([estimates[k] for k in methods],axis=0,weights=weights)
    return estimates


def bar_fractions(image, center, top, bottom, colors, shift):
    """Integrate the colored layers of a published 100%-stacked mass-isotopomer bar."""
    strip=image[top:bottom,center+shift-2:center+shift+3].astype(float)
    ref=np.asarray(colors,float)
    distance=np.linalg.norm(strip[:,:,None,:]-ref[None,None,:,:],axis=3)
    # Error bars, outlines and antialiasing can be black. Inside the colored
    # region interpolate over black gaps using the closest supported color above/below.
    nearest=distance.argmin(axis=2)
    recognized=(distance.min(axis=2)<95)&(nearest>0)
    hits=np.stack([((nearest==j)&recognized).sum(axis=1) for j in range(1,len(colors))],axis=1)
    valid=np.flatnonzero(hits.max(axis=1)>=2)
    labels=np.zeros(len(strip),int)
    if len(valid):
        valid_labels=hits[valid].argmax(axis=1)+1
        limit=min(len(labels),valid[-1]+1)
        yy=np.arange(limit)
        labels[:limit]=valid_labels[abs(yy[:,None]-valid[None,:]).argmin(axis=1)]
    return np.bincount(labels,minlength=len(colors))/len(labels)
