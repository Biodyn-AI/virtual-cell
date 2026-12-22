"""Forecast p21 from its own history and the condition-matched population p53 history."""
import io
import sys
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from repeat_p53_feedback import features, forecast, scales

RESPONSE = (.5, 1.5, 3.)
BASES = ("coupled_0.5h", "coupled_1.5h", "coupled_3h", "coupled_mean")
CANDIDATES = (*BASES, *("blend_"+n for n in BASES))


def scaled_input(driver):
    width = np.ptp(driver, axis=1)
    return np.divide(driver-driver.min(axis=1)[:,None], width[:,None], out=np.zeros_like(driver), where=width[:,None]>0)


def donor_features(driver):
    u = scaled_input(driver)
    return np.column_stack((u[:,-1], u[:,-2], u[:,-3], u[:,-1]-u[:,-3],
                            u[:,-3:].mean(axis=1), u[:,-6:].mean(axis=1), u.mean(axis=1)))


def turnover(z, driver, response_hours, ablate=False):
    # Units cancel in the nonnegative least-squares slope. The intercept accounts
    # for baseline production. Four equivalent historical observations shrink the slope.
    input_signal = scaled_input(driver)
    if ablate:
        input_signal = np.zeros_like(input_signal)
    activation_decay = np.exp(-.5/response_hours)
    retained_protein = np.exp(-.5/8.)
    active = input_signal[:,0].copy()
    historical = np.empty_like(z)
    for k in range(z.shape[1]):
        active = activation_decay*active+(1-activation_decay)*input_signal[:,k]
        historical[:,k] = active
    covariate = historical[:,:-1]
    measured_change = z[:,1:]-retained_protein*z[:,:-1]
    x = covariate-covariate.mean(axis=1)[:,None]
    y = measured_change-measured_change.mean(axis=1)[:,None]
    slope = np.maximum(0,(x*y).sum(axis=1)/((x*x).sum(axis=1)+.25))
    offset = measured_change.mean(axis=1)-slope*covariate.mean(axis=1)
    predicted = z[:,-1]
    for _ in range(3):
        predicted = retained_protein*predicted+offset+slope*active
        active = activation_decay*active+(1-activation_decay)*input_signal[:,-1]
    return predicted


def direct(z, field, driver, flat):
    def design(v, d):
        if flat:
            d = np.broadcast_to(d[:,:1], d.shape).copy()
        return np.column_stack([features(v, field), donor_features(d)])
    x = []; y = []
    for end in range(6, z.shape[1]-2):
        prefix = z[:,:end]
        x.append(design(prefix, driver[:,:end]))
        y.append((z[:,end+2]-prefix[:,-1])/scales(prefix))
    train = np.concatenate(x); target = np.concatenate(y); query = design(z, driver)
    models = {"ridge":Ridge(10.), "boosting":HistGradientBoostingRegressor(loss="absolute_error", max_iter=45,
               max_leaf_nodes=9, min_samples_leaf=16, random_state=72)}
    names = "flat_" if flat else "both_"
    return {names+n:z[:,-1]+scales(z)*model.fit(train,target).predict(query) for n,model in models.items()}


def predict(z, field, donor):
    bank = forecast(z, field)
    bank.update(direct(z,field,donor,False));bank.update(direct(z,field,donor,True))
    for absent in (False,True):
        keys = [name.replace("coupled","ablation") if absent else name for name in BASES]
        for name, response in zip(keys[:-1],RESPONSE,strict=True):
            bank[name] = turnover(z,donor,response,absent)
        bank[keys[-1]] = np.mean([bank[n] for n in keys[:-1]],axis=0)
        for name in keys:
            # This paired ablation changes only the biological production term.
            bank["blend_"+name] = .5*(bank["both_boosting"]+bank[name])
        if absent:
            bank["blend_no_p53_anywhere"] = .5*(bank["flat_boosting"]+bank[keys[-1]])
    bank["exponential_relaxation"] = z.mean(axis=1)+np.exp(-1.5/8.)*(z[:,-1]-z.mean(axis=1))
    return bank


if __name__ == "__main__":
    with np.load(io.BytesIO(sys.stdin.buffer.read()),allow_pickle=False) as packet:
        y, field, donor, ids = (packet[k] for k in ("early","field","upstream","ids"))
    outputs = {"ids":ids}
    for size in (11,13,15,16,19):
        forecast_bank = predict(y[:,:size],field,donor[:,:size])
        outputs["n"+str(size)] = np.column_stack(list(forecast_bank.values()))
        outputs["names"] = np.array(list(forecast_bank))
    buffer = io.BytesIO(); np.savez_compressed(buffer,**outputs);sys.stdout.buffer.write(buffer.getvalue())
