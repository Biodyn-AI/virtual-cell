"""Study 988. Independently check branch eligibility and field registration."""
import pandas as pd
import numpy as np
from test_systems_growth_edges import labels
from scripts import systems_growth_thinning as m
from scripts import systems_growth_thinning_score as score
from scripts import systems_growth_thinning_verify as audit


def test_rates_on_random_replicated_and_missing_partners():
    rng = np.random.default_rng(42)
    frame = pd.DataFrame(rng.integers(0,[6,6,2,2,4],size=(200,5)),
                         columns=['first','second','dose_a','dose_b','line'])
    rows = frame[frame['first']!=frame.second]
    train,query = rows.iloc[:110],rows.iloc[110:]
    np.testing.assert_array_equal(m.coverage(train,query),audit.rates(train,query))


def test_registry_independently():
    old = m.prior.src.prior.src
    previous = labels()+old.primary.NAMES+old.prior.src.NAMES+old.NAMES+m.prior.src.NAMES
    names,entries,groups = score.field(previous+m.NAMES)
    expected,rows,sets = audit.registry(previous+m.NAMES)
    assert names==expected and list(groups)==audit.KEYS
    np.testing.assert_array_equal(entries,[(r[0],r[-1]) for r in rows])
    for g,s in zip(groups.values(),sets,strict=True):
        np.testing.assert_array_equal(g,s)


def test_reconstruction_including_history_fold_exclusion_and_repeated_doses():
    import pandas as pd
    rng = np.random.default_rng(451)
    slots = np.repeat(np.arange(70),7)
    frame = pd.DataFrame(dict(pair=slots,experiment=slots,plate=slots,first=slots,second=slots+1,
                              dose_a=0.,dose_b=1.,line=np.tile(np.arange(7),70)))
    queries = [0,6,7,9,10,14,15,16]
    history = frame.drop(queries)
    query = frame.iloc[queries]
    rows = pd.concat([history,query],ignore_index=True)
    raw = rng.uniform(-5.,120.,size=(len(rows),2,3))
    rows[['a0','a1','a2','b0','b1','b2']] = raw.reshape(len(rows),6)
    y = rng.normal(60.,9.,size=(len(history),3,3))
    start = rng.normal(50.,12.,size=len(query))
    forecast = m.prior.src.features(rows,raw,y,start)
    check = audit.thinned(rows.iloc[:len(y)],rows.iloc[len(y):],y,start,forecast)
    np.testing.assert_allclose(check[0],forecast['features'][-1],atol=1.e-10)
    np.testing.assert_array_equal(check[:,0,12],[32.,16.,8.])
