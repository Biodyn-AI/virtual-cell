"""Descriptive decomposition of how much individual forecasts changed from 991."""
from pathlib import Path
import gzip
import json
import sys
import numpy as np
from scripts.five_expected_rank_run import checked,write


def measure(loss,names,anchor,new,winner):
    count = len(names)
    pairs = count*(count-1)//2
    assert loss.shape[1]==count+3*pairs
    def column(i,j):
        return count+i*(2*count-i-1)//2+(j-i-1)
    gaps = []
    def dist(i,j):
        if i==j:
            return np.zeros(len(loss))
        k = column(*sorted((i,j)))
        value = 2*(loss[:,i]+loss[:,j])-4*loss[:,k]
        for offset,p in [(pairs,.25),(2*pairs,.75)]:
            if i>j:
                p = 1-p
            alternate = (p*loss[:,i]+(1-p)*loss[:,j]-loss[:,k+offset])/(p*(1-p))
            gaps.append(float(np.max(np.abs(alternate-value))))
        return value
    a,b = names.index(anchor),names.index(new)
    fields = winner.split(':')
    p = int(fields[0])/100 if len(fields)==2 else .5
    members = fields[-1].split('+')
    i,j = names.index(members[0]),names.index(members[-1])
    spread = p*(1-p)*dist(i,j)
    def leader(k):
        return p*dist(k,i)+(1-p)*dist(k,j)-spread
    chosen = i if i==j else column(i,j)+{.5:0,.25:pairs,.75:2*pairs}[p]
    expected = p*loss[:,i]+(1-p)*loss[:,j]-spread
    gaps.append(float(np.max(np.abs(loss[:,chosen]-expected))))
    size = dist(a,b).mean()
    target = leader(a).mean()
    change = (loss[:,a]-loss[:,b]).mean()
    gap = (loss[:,a]-loss[:,chosen]).mean()
    alignment = (size+target-leader(b).mean())/(2*np.sqrt(size*target))
    assert max(gaps)<2.e-13 and size>0 and target>0 and abs(alignment)<1+1.e-10
    return dict(size=size,leader_size=target,alignment=alignment,linear=change+size,
                gain=change,gap=gap,closed_pct=100*change/gap,check=max(gaps),winner=winner)


def diagnose(root,pin):
    if not __debug__:        raise RuntimeError('Assertions required')
    source = json.loads(gzip.decompress(checked(root/'scores/summary.json.gz',pin).read_bytes()))
    assert source['study']==997
    records = {}
    for site,values in source['sites'].items():
        name = site+'.npy'
        panel = np.load(checked(root/'scores'/name,source['files'][name]))
        item = measure(panel,source['methods'],'orderflow991','specialists997',values['previous']['winner'])
        assert abs(item['gain']-values['orderflow991']['gain'])<1e-13
        assert abs(item['gain']-item['gap']-values['previous']['gain'])<1e-13
        records[site] = item
    return write(root/'direction.json',dict(study=997,score=pin,sites=records))


if __name__=='__main__':
    print(diagnose(Path(sys.argv[1]),sys.argv[2]))
