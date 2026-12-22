"""Early nascent transcription, recruitment lag and shared ribosomes for human MCF7."""
from collections import Counter, defaultdict

import numpy as np

from vhcell.systems_elongation import mature


def transcripts(lines, study):
    """Select the specified source columns. Ignore late doses and all fitted annotations."""
    rows = iter(lines)
    header = next(rows).rstrip().split('\t')
    if study == 'hah':
        if header[:9] != 'Chr Start End Str RefSeqID GeneSymbol VEH E2_10m E2_40m'.split():
            raise ValueError('Hah column order')
        stop = 9
    elif study == 'wang':
        if (not header[0].startswith('Gene ID ') or header[1:5] != ['chr','start','end','strand']
                or header[7:9] != ['Copies in Genome','Symbol'] or len(header)<19
                or any(f'_{tag}_UCSC_hg19/' not in header[i] or 'RPKM' not in header[i]
                       for i,tag in enumerate(('Veh1','Veh2','E2_1','E2_2'),15))):
            raise ValueError('Wang column order')
        stop = 19
    else:
        raise ValueError('Unknown assay')
    for line in rows:
        row = line.rstrip('\r\n').split('\t',stop)[:stop]
        if study == 'hah':
            chrom,start,end,strand,accession,symbol = row[:6]
            single = True
        else:
            accession,chrom,start,end,strand = row[:5]
            single,symbol = row[7]=='1',row[8]
        chrom = chrom.removeprefix('chr')
        if chrom=='M':
            chrom='MT'
        try:
            values = [float(x) for x in row[6 if study=='hah' else 15:]]
        except ValueError:
            values = [np.nan]*(3 if study=='hah' else 4)
        yield accession,symbol,chrom,strand,int(end)-int(start),single,values


def aggregate(records, genes, chromosomes, ambiguous):
    """Reject locus conflicts before filtering repeated IDs or invalid measurements."""
    names = {g:i for i,g in enumerate(genes)}
    repeats = Counter(row[0] for row in records)
    locations = defaultdict(set)
    counts = Counter(rows=len(records))
    selected = defaultdict(list)
    for accession,symbol,chrom,strand,span,single,values in records:
        if symbol not in names:
            continue
        counts['exact_rows'] += 1
        i = names[symbol]
        if not (single and accession.startswith('NM_')) or ambiguous[i]:
            continue
        locations[i].add((chrom,strand))
        if repeats[accession]>1:
            counts['repeated_rows'] += 1
            continue
        if span<=0 or not np.isfinite(values).all() or min(values)<0 or sum(values)<=0:
            counts['invalid_rows'] += 1
            continue
        selected[i].append((accession,span,values))
    valid = set(map(str,range(1,23)))|{'X','Y','MT'}
    values = np.zeros((len(genes),len(records[0][-1])))
    spans = np.zeros(len(genes))
    ids = ['']*len(genes)
    counts['candidate_genes'] = len(locations)
    for i,loc in locations.items():
        if len(loc)!=1 or any(c not in valid or c!=chromosomes[i] or s not in ('+','-') for c,s in loc):
            counts['conflict_genes'] += 1
            continue
        if not selected[i]:
            continue
        keep,span,signals = zip(*selected[i])
        ids[i] = ' '.join(sorted(keep))
        spans[i] = np.median(span)
        values[i] = np.median(signals,axis=0)
        counts['transcripts'] += len(keep)
        counts['genes'] += 1
    return dict(values=values,span=spans,ids=ids,counts=dict(counts))


def signals(x):
    use = x.sum(1)>0
    if x.shape[1]==3:
        basal = x[:,0]
        before,after = basal[:,None],x[:,1:]
    else:
        basal = x[:,:2].mean(1)
        before = np.column_stack((basal,x[:,:2]))
        after = np.column_stack((x[:,2:].mean(1),x[:,2:]))
    offset = .1*np.median(basal[basal>0])
    if not np.isfinite(offset) or offset<=0 or not np.isfinite(x).all() or x.min()<0:
        raise ValueError('Invalid source')
    log = np.log2((after+offset)/(before+offset))
    log[use] -= np.median(log[use],axis=0)
    return dict(log=log,vehicle=basal,offset=offset,support=use)


def kinetics(early,late,delay,half_min,wait):
    """Exact response of normalized precursor, total and young RNA after transit."""
    knots = np.array([0.,10.,40.,60.])
    inputs = np.exp2(np.column_stack((np.zeros_like(early),early,late,late)))

    def filter_at(rate):
        return mature(knots,inputs,delay,rate,knots[[0,-1]])[-1]

    alpha = np.full(len(early),np.log(2.)/2.5)
    precursor = filter_at(alpha)

    def cascade(rate):
        if np.any(np.isclose(rate,alpha)):
            raise ValueError('Coincident rates outside registered range')
        return (alpha*filter_at(rate)-rate*precursor)/(alpha-rate)

    r = np.log(2.)/half_min
    total = cascade(r)
    if wait:
        faster = r+1./wait
        basal = r/faster
        young = basal*cascade(faster)
    else:
        young = basal = np.zeros_like(early)
    eligible = (total-young)/(1.-basal)
    if np.any(total<=young) or np.any(young<0) or np.any(precursor<=0):
        raise ValueError('Invalid RNA subpool')
    return dict(P=precursor,M=total,Y=young,A=eligible,basal_young=basal)


def polysome(loading):
    """Negative-binomial chance that an eligible RNA carries two or more ribosomes."""
    return 1.-(2./(2.+loading))**2*(1.+2.*loading/(2.+loading))


def build(hah,wang,span_bp,half_min,loading):
    h,w = signals(hah),signals(wang)
    h10,h40 = h['log'].T
    w40,w1,w2 = w['log'].T
    n = h['support'].astype(int)+w['support']
    late = (h40+w40)/np.maximum(n,1)
    early = np.where(h['support'],h10,.25*late)
    output = dict(hah10=h10,hah40=h40,wang40=w40,wang1=w1,wang2=w2,
                  hah_vehicle=h['vehicle'],wang_vehicle=w['vehicle'],
                  hah_support=h['support'],wang_support=w['support'],
                  early=early,late=late,span_bp=span_bp,half_min=half_min,loading=loading)
    prior = polysome(loading)
    if (np.any(loading<=0) or np.any(span_bp<=0) or np.any(half_min<15) or np.any(half_min>1440)):
        raise ValueError('Out of range inputs')

    def variant(name,wait=5.,scale=1.,start=early,stop=late,lifetime=half_min,delay=span_bp/2000.):
        state = kinetics(scale*start.clip(-3,3),scale*stop.clip(-3,3),delay,lifetime,wait)
        free = 1./(.25+.75*np.average(state['A'],weights=loading))
        chance = polysome(free*loading)
        direct = np.log2(state['A']/state['M'])
        raw = direct+np.log2(chance/prior)
        output[name] = raw-np.median(raw)
        if name=='recruitment':
            output.update(state,raw=raw,free=np.full(len(raw),free),probability=chance,
                          basal_probability=prior,unconstrained=direct-np.median(direct),
                          total=np.log2(state['M']),eligible=np.log2(state['A']))

    variant('recruitment')
    variant('immediate',wait=0.)
    variant('fast',wait=1.)
    variant('slow',wait=20.)
    variant('no_transit',delay=np.zeros(len(loading)))
    variant('fixed_lifetime',lifetime=np.full(len(loading),240.))
    variant('hah_only',start=h10,stop=h40)
    variant('wang_only',start=w40/4.,stop=w40)
    variant('half',scale=.5)
    variant('double',scale=2.)
    if not np.isfinite(list(output.values())).all():
        raise ValueError('Nonfinite results')
    return output
