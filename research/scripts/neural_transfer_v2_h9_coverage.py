"""Select the H9 all-target pilot panel using guide and cell-state annotations only."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
from neural_transfer_v2_h9_observe import design_mapping


def census(directory,calls,bank,output):
    with np.load(directory/'chahrour-cell-labels.npz') as d:
        npc=set(d['barcodes'][np.isin(d['cluster'],['2','4','6'])].tolist())
    with np.load(directory/'chahrour-feature-axis.npz') as f:
        mapping,_=design_mapping(directory/'chahrour-guide-design.tsv.gz',f['id'].tolist(),f['name'].tolist())
    counts=Counter()
    with np.load(calls) as guides:
        for b,g in zip(guides['barcodes'].astype(str),guides['guides'].astype(str)):
            if b in npc:
                gene=mapping[g]
                if gene is not None:counts[(int(b.rsplit('-',1)[1]),gene)]+=1
    targets=sorted(set(g for _,g in counts if g!='non-targeting'))
    matrix={g:[0,0,0,0] for g in targets}
    lanes=sorted(set(l for l,_ in counts))
    for (l,g),n in counts.items():
        if g!='non-targeting' and counts[l,'non-targeting']>=10:
            matrix[g][(l-1)%4]+=n
    selected=[g for g in targets if min(matrix[g])>=10]
    with np.load(bank) as f:
        np.savez_compressed(output,targets=np.array(selected,dtype=str),genes=f['genes'])
    qc={'selected':selected,'all_target_coverage':matrix,
        'controls_per_acquisition':{str(l):counts[l,'non-targeting'] for l in lanes}}
    output.with_suffix('.json').write_text(json.dumps(qc,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('directory','calls','bank','output'):p.add_argument(k,type=Path)
    census(**vars(p.parse_args()))
